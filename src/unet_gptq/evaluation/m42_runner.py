"""Explicit M4-2 reconstruction and ROI scoring. The default only checks the frozen inputs."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from brain_ddpm_scratch_v1 import reconstruct as m2
from brain_ddpm_scratch_v1.data import checked_path, ifft2c, measured_calibration
from unet_gptq.diffusion.brain_coarse_refine import coarse_refine, draw_noise
from unet_gptq.evaluation import m4_plan, m42, m42_compare, paired, roi_eval
from unet_gptq.evaluation.paired import check, load, sha, write_json
from unet_gptq.quantization.activation import ActivationInputs, BACKEND


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


class LoggedInputs(ActivationInputs):
    """Count actual calls at each registered input, including replay."""
    def apply_input(self, name, module, args):
        check(name not in self.seen, "repeated activation site")
        self.seen[name] = self.mode
        return super().apply_input(name, module, args)


def sample(net, hooks, bits, obs, mask, alpha, noise):
    log = []

    def denoise(x, t):
        hooks.mode = bits[len(log)]
        hooks.seen = {}
        y = net(x, t)
        check(hooks.seen.keys() == hooks.layers.keys() and set(hooks.seen.values()) == {hooks.mode},
              "incomplete activation execution")
        log.append(hooks.mode)
        return y

    result = coarse_refine(denoise, obs, mask, acs_width=24, alpha_bar=alpha, samples=1,
                           sense_step=.8, noise=noise)
    m4_plan.verify_trace(result.trace)
    check(log == bits, "different activation schedule")
    return result, log


def replay(net, hooks, bits, obs, mask, alpha, noise, generated, zf, scale):
    first, log = sample(net, hooks, bits, obs, mask, alpha, noise)
    second, repeated = sample(net, hooks, bits, obs, mask, alpha, generated)
    check(log == repeated and first.trace == second.trace and float(first.scale) == float(second.scale) == scale,
          "trace or ACS replay mismatch")
    images = {}
    for name, attr in (("zero_filled","zero_filled"), ("coarse","coarse"), ("refined","image")):
        x = getattr(first, attr)
        check(torch.equal(x, getattr(second, attr)) and x.dtype == torch.complex64
              and x.shape == mask.shape and torch.isfinite(x).all(), "invalid replay: " + name)
        images[name] = x.cpu().numpy()
    check(np.array_equal(images["zero_filled"], zf), "M3 ZF mismatch")
    return images, first.trace, log


def read_case(case, path):
    archive = Path(case["w4_npz"])
    check(sha(archive) == case["w4_npz_sha256"], "different M3 archive")
    with np.load(archive, allow_pickle=False) as z:
        meta = json.loads(z["metadata"].item())
        mask, zf = z["mask"], z["zero_filled"]
    check(digest(mask) == case["mask_sha256"] and meta["acs_scale"] == case["acs_scale"], "M3 mask or scale")
    with h5py.File(path, "r") as h:
        full = torch.from_numpy(h["kspace"][case["slice_index"]].astype(np.complex64))
    mask = torch.from_numpy(mask)
    obs = full * mask
    sens, scale = measured_calibration(obs, mask, 24)
    check(abs(float(scale)/case["acs_scale"] - 1) < 1e-5, "ACS mismatch")
    ref = ((sens.conj()*ifft2c(full)).sum(0)/case["acs_scale"]).abs().numpy().astype(float)
    check(digest(ref) == case["reference_sha256"], "M3 reference mismatch")
    return meta, mask, zf, obs, ref


def verified_outputs(folder, arms, cases):
    """Reuse only complete archives with matching replay evidence and bit schedules."""
    found = {}
    with (folder/"replay.jsonl").open() as proof:
        for line in proof:
            entry = json.loads(line)
            i, name = entry["index"], entry["policy"]
            check(0 <= i < len(cases) and name in arms and (i,name) not in found,
                  "invalid or duplicated replay record")
            path = folder/name/f"{i}.npz"
            check(entry["replay"] is True and entry["sites"] == 55 and entry["bits"] == arms[name]
                  and sha(path) == entry["sha256"], "archive or replay evidence changed")
            found[i,name] = entry["observed_sha256"]
    return found


def score(args, cases, names):
    for stage in ("coarse", "refined"):
        folder = args.out/stage
        folder.mkdir()
        for name in names:
            if name == "B0":
                continue
            documents = []
            for i,c in enumerate(cases):
                def spec(arm):
                    return dict(npz=str(args.out/arm/f"{i}.npz"), image_key=stage)
                documents.append(dict(c, reference=str(args.out/f"{i}.npy"),
                                      a4=spec("B0"), selective_a8=spec(name)))
            listing = folder/(name+".json")
            write_json(listing, documents)
            roi_eval.run(argparse.Namespace(comparison="activation", cases=listing, out=folder/name))
        opt = argparse.Namespace(**vars(args))
        opt.scores, opt.out = folder, args.out/(stage+"-stats")
        m42_compare.compare(opt)
    def deltas(stage):
        rows = paired.read_csv(args.out/(stage+"-stats")/"boxes.csv")
        return {(r["comparison"], r["exam"], r["slice"], r["roi"]):float(r["delta_roi_nmse"]) for r in rows}
    coarse, final = deltas("coarse"), deltas("refined")
    check(coarse.keys() == final.keys(), "different stage targets")
    paired.table(args.out/"directions.csv", [
        dict(comparison=k[0], exam=k[1], slice=k[2], roi=k[3], coarse=v, refined=final[k],
             sign_change=np.sign(v) != np.sign(final[k])) for k,v in coarse.items()])


@torch.inference_mode()
def run(args):
    root = args.prepared
    args.plan, args.cases = root/"m42-plan/policies.json", root/"cases.json"
    hashes = load(root/"inputs.json")
    for field, path in dict(policies=args.plan, cases=args.cases, fp=args.fp, w4=args.weights,
                            calibration=args.calibration, protocol=args.protocol, m0=args.manifest).items():
        check(sha(path) == hashes[field], "changed input: " + field)
    plan, cases = load(args.plan), load(args.cases)
    check(sha(args.cases) == plan["cases_sha256"], "cases changed")
    paired.source(args, plan)
    arms = m42.verify_plan(plan).copy()
    if args.legacy:
        arms["B1"] = plan["legacy_B1"]
    reconstruct(args, hashes, arms, cases)
    if args.execute:
        score(args, cases, arms)


@torch.inference_mode()
def reconstruct(args, hashes, arms, cases):
    """Use an already verified set of schedules and preserve per-policy replay proofs."""
    volumes = [v for v in load(args.manifest)["volumes"] if v["split"] == "val"]
    net, alpha, step, kind = m2.load_fp(args.fp, args.manifest, 24, "cpu")
    check((step,kind) == (100000,"model"), "wrong source model")
    net.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True), strict=True)
    scales = load(args.calibration)["scales"]
    with LoggedInputs(net) as hooks:
        check(len(scales) == 55 and hooks.layers.keys() == scales.keys(), "different activation sites")
        hooks.scales = {name:{int(k):v for k,v in values.items()} for name, values in scales.items()}
        # A synthetic probe exercises the pre-hooks without reading any validation image.
        for bits in (4, 8):
            hooks.mode, hooks.seen = bits, {}
            probe = net(torch.zeros(1, 2, 32, 32), torch.tensor([0]))
            check(torch.isfinite(probe).all() and hooks.seen == dict.fromkeys(scales, bits),
                  "activation probe failed")
        print(f"Verified {len(scales)} sites, {len(cases)} slices and {len(arms)} schedules.", flush=True)
        if not args.execute:
            return
        check(args.data_root and args.out and torch.cuda.is_available(), "execution requires CUDA, data root and new output")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        net = net.cuda()
        # Use the stage's original device-specific diffusion schedule.
        from brain_ddpm_scratch_v1.train import cosine_alpha_bar
        alpha = cosine_alpha_bar(1000, "cuda")
        args.out.mkdir(parents=True, exist_ok=args.resume)
        lock = (args.out/"runner.lock").open("a")
        hooks.callback(lock.close)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            check(load(args.out/"inputs.json") == hashes and load(args.out/"arms.json") == arms,
                  "cannot resume a different experiment")
            completed = verified_outputs(args.out, arms, cases)
        else:
            write_json(args.out/"inputs.json", hashes)
            write_json(args.out/"arms.json", arms)
            completed = {}
        for arm in arms:
            (args.out/arm).mkdir(exist_ok=args.resume)
        cache, paths = {}, {}
        with (args.out/"replay.jsonl").open("a" if args.resume else "x") as proof:
            order = sorted(range(len(cases)), key=lambda i: cases[i]["cohort"] != "pilot8")
            for n,i in enumerate(order,1):
                case = cases[i]
                r = case["record_index"]
                if r not in paths:
                    paths[r] = checked_path(args.data_root, volumes[r], verify_hash=True)
                m, mask, zf, obs, ref = read_case(case, paths[r])
                reference = args.out/f"{i}.npy"
                if args.resume and reference.exists():
                    check(np.array_equal(np.load(reference, allow_pickle=False),ref), "reference changed")
                else:
                    with reference.open("xb") as f:
                        np.save(f, ref, allow_pickle=False)
                key = case["noise_sha256"]
                if key not in cache:
                    path = Path(m["noise_file"])
                    check(sha(path) == key, "noise file changed")
                    bank = np.load(path, allow_pickle=False)
                    generated = draw_noise(1, 1, mask.shape)
                    check(np.array_equal(bank, generated), "M3 noise replay failed")
                    cache[key] = torch.from_numpy(bank).cuda(), torch.from_numpy(generated).cuda()
                observed_hash = digest(obs.numpy())
                obs, mask_gpu = obs.cuda(), mask.cuda()
                for name, bits in arms.items():
                    if (i,name) in completed:
                        check(completed[i,name] == observed_hash, "observed data changed")
                        continue
                    images, trace, log = replay(net, hooks, bits, obs, mask_gpu, alpha, *cache[key], zf, case["acs_scale"])
                    metadata = dict(m, trace=trace, activation_bits_by_call=log, execution_path=BACKEND,
                                    activation_calibration_sha256=hashes["calibration"], policy=name,
                                    observed_sha256=observed_hash, reference_sha256=case["reference_sha256"])
                    output = args.out/name/f"{i}.npz"
                    with output.open("xb") as f:
                        np.savez(f, **images, mask=mask.numpy(), metadata=json.dumps(metadata, allow_nan=False))
                    with np.load(output, allow_pickle=False) as z:
                        check(all(np.array_equal(z[k],v) for k,v in images.items()), "archive mismatch")
                    proof.write(json.dumps(dict(index=i, policy=name, bits=log, sites=55, sha256=sha(output),
                                                replay=True, observed_sha256=observed_hash,
                                                **{k:digest(v) for k,v in images.items()}))+"\n")
                    proof.flush()
                print(f"Verified {n}/{len(cases)} slices with replay.", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest","protocol","prepared","weights","fp","calibration","data-root","out"):
        parser.add_argument("--"+field, type=Path, required=field not in ("data-root","out"))
    parser.add_argument("--legacy", action="store_true", help="Also run original B1 separately")
    parser.add_argument("--resume", action="store_true", help="Verify and reuse completed replay records")
    parser.add_argument("--execute", action="store_true", help="Run new GPU reconstructions and scoring")
    run(parser.parse_args())
