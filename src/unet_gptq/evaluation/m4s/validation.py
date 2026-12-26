"""Run frozen S2 schedules on the additional validation cohort only."""
import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch

from brain_ddpm_scratch_v1.train import cosine_alpha_bar
from .. import m42_runner as runner, m4_plan, paired
from ..paired import check, load, read_csv, sha, write_json
from . import remeasure

TARGETS = {"S2-C12-old": "C12", "S2-C12-L2": "squared_l2_top12",
           "S2-C12-Norm": "normalized_squared_l2_top12", "S2-Sigma8": "squared_l2_sigma"}
COUNTS = (12, 6, 3, 2)


def schedules(frozen):
    arms = {"S2-B0": [4]*120}
    controls = {}
    for (target, key), n in zip(TARGETS.items(), COUNTS, strict=True):
        bits = frozen[key]["activation_bits_by_call"]
        check(len(bits) == 120 and bits[:100].count(8) == n and bits[100:].count(8) == 12-n
              and bits.count(4) == 108, "wrong stage budget")
        arms[target] = bits
        controls[target] = []
        for seed in m4_plan.SEEDS:
            rng = np.random.default_rng(seed)
            chosen = set(rng.choice(100, n, replace=False))
            chosen.update(100+rng.choice(20, 12-n, replace=False))
            name = f"S2-Random-{n}-{12-n}-{seed}"
            controls[target].append(name)
            arms[name] = remeasure.bits(chosen)
    for name in ("relative_l2_top12", "relative_l2_sigma", "normalized_squared_l2_sigma"):
        target = "S2-C12-L2" if name.endswith("top12") else "S2-Sigma8"
        check(frozen[name]["activation_bits_by_call"] == arms[target], "changed alias")
    unique = {}
    mapping = {n: unique.setdefault(tuple(b), n) for n, b in arms.items()}
    return {n: arms[n] for n in unique.values()}, controls, mapping


def prepare(args):
    records, ids, c12, prev, provenance = remeasure.inputs(args)
    *_, summary, schedules_s2 = remeasure.analyze(records, ids, c12, prev["normalized_epsilon"])
    prior = load(args.sensitivity/"manifest.json")
    for file, value in prior["files"].items():
        check(sha(args.sensitivity/file) == value, "changed M4-1 output")
    policies = load(args.sensitivity/"policies.json")
    check(prior["provenance"] == provenance and policies["scale_sha256"] == sha(args.frozen)
          and schedules_s2 == policies["schedules"] and summary == load(args.sensitivity/"summary.json"),
          "S2 policies do not reproduce")
    arms, controls, mapping = schedules(schedules_s2)
    args.cases = args.prepared/"cases.json"
    old = load(args.prepared/"inputs.json")
    plan = load(args.prepared/"m42-plan/policies.json")
    check(sha(args.cases) == old["cases"] == plan["cases_sha256"], "changed validation list")
    paired.source(args, plan)
    volumes = [v for v in load(args.manifest)["volumes"] if v["split"] == "val"]
    pilot = {volumes[i]["group_id"] for i in plan["protocol"]["evaluation_records"]}
    cases = [c for c in load(args.cases) if c["cohort"] == "additional"]
    check(len(cases) == 131 and len({c["group"] for c in cases}) == 15
          and all(c["group"] not in pilot and c["source_sha256"] == volumes[c["record_index"]]["sha256"]
                  and sha(Path(c["w4_npz"])) == c["w4_npz_sha256"] for c in cases), "wrong cohort")
    audit = args.root/"audit"
    meta = load(audit/"manifest.json")
    check(meta["cases"] == old["cases"] and all(sha(audit/k) == meta["files"][k]
          for k in ("wide.csv", "frozen_keys.csv")), "changed frozen keys")
    def key(r):
        return r["exam"], int(r["slice"]), int(r["roi"])
    fixed = read_csv(audit/"frozen_keys.csv")
    wide = read_csv(audit/"wide.csv")
    keys = {(c["group"], c["slice_index"], j) for c in cases for j in range(len(c["rois"]))}
    check(len(keys) == len(wide) == 340 and keys == set(map(key, wide))
          and len(fixed) == len(set(map(key, fixed))) == 146
          and set(map(key, fixed)) == {key(r) for r in wide if float(r["w4_roi_nmse"]) <= float(r["zf_roi_nmse"])},
          "wrong fixed subset")
    experiment = dict(provenance=provenance, cases=old["cases"], audit=sha(audit/"manifest.json"),
                      policies=sha(args.sensitivity/"policies.json"), arms=arms, controls=controls,
                      canonical=mapping, cohort="additional", bootstrap_seed=1, repeats=10000,
                      random_seeds=list(m4_plan.SEEDS), reference="existing W4 FP32",
                      contrasts="each target minus mean of matched random seeds, B0 and reference",
                      runner=sha(Path(__file__)))
    return experiment, cases, volumes


def check_reference(meta, case, plan):
    source = plan["provenance"]["sources"]
    check(meta["split"] == "val" and meta["role"] == "evaluation" and meta["weight_kind"] == "model"
          and meta["precision"] == "gptq_w4" and meta["checkpoint_sha256"] == source["w4"]
          and meta["source_fp_sha256"] == source["fp"] and "activation_bits_by_call" not in meta
          and all(meta[k] == case[k] for k in ("source_sha256", "record_index", "slice_index",
                                               "mask_sha256", "noise_sha256")), "wrong reference")
    m4_plan.verify_trace(meta["trace"])


def scale_sequence(frozen):
    tables = {}
    for stage, groups in frozen["scales"].items():
        for key, layers in groups.items():
            tables[stage, key] = {n: {int(b): s for b, s in scales.items()} for n, scales in layers.items()}
    return [tables[c["stage"], c["scale_group"]] for c in frozen["calls"]]


def sample(net, hooks, scales, bits, obs, mask, alpha, noise, cache, *, fill=False):
    # Reuse only the all-A4 prefix. After the first A8 each trajectory is independent.
    prefix = bits.index(8) if 8 in bits and cache else 0
    log = []

    def denoise(x, t):
        j = len(log)
        hooks.mode, hooks.scales, hooks.seen = bits[j], scales[j], {}
        if j < prefix:
            before, prediction = cache[j]
            check(bits[j] == 4 and torch.equal(x, before), "different prefix input")
        else:
            prediction = net(x, t)
            check(hooks.seen == dict.fromkeys(hooks.layers, bits[j]), "missing activation")
            if fill and j < 100:
                cache.append((x.clone(), prediction.clone()))
        log.append(hooks.mode)
        return prediction

    result = runner.coarse_refine(denoise, obs, mask, acs_width=24, alpha_bar=alpha, samples=1,
                                  sense_step=.8, noise=noise)
    m4_plan.verify_trace(result.trace)
    check(log == bits, "wrong schedule")
    return result, prefix


@torch.inference_mode()
def reconstruct(args, plan, cases, volumes):
    out = args.out
    check(torch.cuda.is_available(), "CUDA unavailable")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    net, _, step, kind = runner.m2.load_fp(args.trial/"run/selected_fp.pt", args.manifest, 24, "cpu")
    check((step, kind) == (100000, "model"), "wrong FP source")
    net.load_state_dict(torch.load(args.trial/"w4-g64/model/weights_w4.pt", map_location="cpu", weights_only=True))
    net.eval().cuda()
    alpha = cosine_alpha_bar(1000, "cuda")
    frozen = load(args.frozen)
    scales = scale_sequence(frozen)
    paths, noises = {}, {}
    with runner.LoggedInputs(net) as hooks, (out/"runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(len(hooks.layers) == 55 and all(s.keys() == hooks.layers.keys() for s in scales), "wrong sites")
        print(f"Ready: {len(cases)} slices x {len(plan['arms'])} unique schedules", flush=True)
        for i, case in enumerate(cases):
            dest = out/str(i)
            dest.mkdir(exist_ok=True)
            rid = case["record_index"]
            if rid not in paths:
                paths[rid] = runner.checked_path(args.data_root, volumes[rid], verify_hash=True)
            meta, mask, zf, obs, ref = runner.read_case(case, paths[rid])
            check_reference(meta, case, plan)
            observed = runner.digest(obs.numpy())
            ref_file = dest/"ref.npy"
            if ref_file.exists():
                check(runner.digest(np.load(ref_file, allow_pickle=False)) == case["reference_sha256"], "ref drift")
            else:
                with ref_file.open("xb") as f:
                    np.save(f, ref, allow_pickle=False)
            key = case["noise_sha256"]
            if key not in noises:
                path = Path(meta["noise_file"])
                check(sha(path) == key, "noise mismatch")
                noise = np.load(path, allow_pickle=False)
                generated = runner.draw_noise(1, 1, mask.shape)
                check(np.array_equal(noise, generated), "noise replay failed")
                noises[key] = torch.from_numpy(noise).cuda()
            noise = noises[key]
            obs, mask = obs.cuda(), mask.cuda()
            cache = []
            for name, bits in plan["arms"].items():
                path = dest/(name+".npz")
                if path.exists():
                    with np.load(path, allow_pickle=False) as z:
                        verify_output(z, name, meta, case, plan, zf, observed)
                    continue
                result, prefix = sample(net, hooks, scales, bits, obs, mask, alpha, noise, cache, fill=name=="S2-B0")
                check(float(result.scale) == case["acs_scale"] and np.array_equal(result.zero_filled.cpu().numpy(), zf),
                      "different scale or ZF")
                if i == 0:
                    repeated, _ = sample(net, hooks, scales, bits, obs, mask, alpha,
                                         torch.from_numpy(runner.draw_noise(1, 1, mask.shape)).cuda(), [])
                    check(torch.equal(result.image, repeated.image) and torch.equal(result.coarse, repeated.coarse)
                          and result.trace == repeated.trace, "full replay failed")
                    del repeated
                images = dict(coarse=result.coarse.cpu().numpy(), refined=result.image.cpu().numpy())
                proof = dict(policy=name, bits=bits, sites=55, shared_prefix=prefix, replay=True,
                             full_repeat=i == 0, mask=case["mask_sha256"], noise=key, observed=observed,
                             reference=case["reference_sha256"], w4=case["w4_npz_sha256"],
                             scale=sha(args.frozen), trace=result.trace, zf=runner.digest(zf),
                             images={k: runner.digest(v) for k, v in images.items()})
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(f, **images, proof=json.dumps(proof, allow_nan=False))
                with np.load(tmp, allow_pickle=False) as z:
                    verify_output(z, name, meta, case, plan, zf, observed)
                tmp.replace(path)
                if i == 0:
                    print("Full repeat passed", name, flush=True)
            print(f"Verified {i+1}/{len(cases)} slices", flush=True)
    print("Reconstruction complete", flush=True)


def verify_output(z, name, meta, case, plan, zf, observed=None):
    p = json.loads(z["proof"].item())
    check(p["policy"] == name and p["bits"] == plan["arms"][name] and p["sites"] == 55
          and p["scale"] == plan["provenance"]["frozen_scale"] and p["replay"]
          and p["reference"] == case["reference_sha256"] and p["w4"] == case["w4_npz_sha256"]
          and p["mask"] == meta["mask_sha256"] and p["noise"] == meta["noise_sha256"]
          and p["zf"] == runner.digest(zf) and (observed is None or p["observed"] == observed),
          "unpaired reconstruction")
    m4_plan.verify_trace(p["trace"])
    for k in ("coarse", "refined"):
        x = z[k]
        check(x.shape == zf.shape and x.dtype == np.complex64 and np.isfinite(x).all()
              and p["images"][k] == runner.digest(x), "invalid replay image")
    return p


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "frozen", "sigma", "trial", "profile", "prepared", "previous", "protocol",
                 "manifest", "out", "data-root", "sensitivity"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("action", choices=("prepare", "run", "score"))
    return parser.parse_args()


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    args = parse()
    plan, cases, volumes = prepare(args)
    if args.action == "prepare":
        for rid in {c["record_index"] for c in cases}:
            runner.checked_path(args.data_root, volumes[rid])
        args.out.mkdir()
        write_json(args.out/"plan.json", plan)
        print("Prepared", len(plan["arms"]), "schedules and", len(cases), "additional validation slices")
    else:
        check(load(args.out/"plan.json") == plan, "changed experiment")
        if args.action == "run":
            reconstruct(args, plan, cases, volumes)
        else:
            from .validation_stats import score
            score(args, plan, cases)
