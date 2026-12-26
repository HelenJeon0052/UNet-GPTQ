"""One-slice M4-3 diagnostic. Compare full trajectories to a bounded B0 prefix."""
import os
from pathlib import Path

import numpy as np
import torch

from ..paired import check, load, read_csv, sha, write_json
from . import coarse12 as c
from . import validation as v

GROUPS = (("B0", "C0F6"), ("C6F0", "C6F6", "C6F6_late"))


def schedules(rows, plan):
    promoted = {
        "B0": set(), "C0F6": set(range(100, 106)), "C6F0": set(range(94, 100)),
        "C6F6": set(range(94, 106)),
        "C6F6_late": set(range(94, 100)) | set(range(114, 120)),
    }
    arms = {}
    for name, indices in promoted.items():
        bits = [int(r[name]) for r in rows]
        check(bits == [8 if j in indices else 4 for j in range(120)], "wrong calls for " + name)
        arms[name] = bits
    check(all(arms[k] == bits for k, bits in plan["gate"].items()), "different branch gate")
    arms[c.NEW] = plan["arms"][c.NEW]
    # Deliberately cross the 100-entry boundary. This is not a quality arm.
    arms["boundary_102"] = [4]*102 + [8]*12 + [4]*6
    return arms


def verify_groups(evidence):
    for group in GROUPS:
        for name in group[1:]:
            for key in ("coarse", "first_refine"):
                check(evidence[name][key] == evidence[group[0]][key], f"{name} mismatch at {key}")


def verify_pair(full, cached):
    left, first = full
    right, resumed = cached
    check(left.trace == right.trace, "different draw or DC trace")
    for field in ("coarse", "image", "zero_filled", "sensitivity", "scale", "first_refine"):
        a, b = ((first, resumed) if field == "first_refine"
                else (getattr(left, field), getattr(right, field)))
        check(a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b),
              "different cached result at " + field)


def check_saved(args, name, result, first):
    if name in ("C6F6", "C6F0"):
        file = args.out/(name+"-gate.npz")
    elif name == "B0":
        file = args.reuse/"0/S2-B0.npz"
    elif name == c.NEW:
        file = args.out/"0"/(name+".npz")
    else:
        return
    with np.load(file, allow_pickle=False) as archive:
        for key, tensor in (("coarse", result.coarse), ("refined", result.image),
                            ("first_refine", first)):
            if key == "first_refine" and name not in ("C6F6", "C6F0"):
                continue
            saved, live = archive[key], tensor.cpu().numpy()
            check(saved.dtype == live.dtype and np.array_equal(saved, live), "different archive " + name)


@torch.inference_mode()
def run(args):
    plan, cases, volumes = c.prepare(args)
    check(plan == load(args.out/"plan.json"), "changed comparison plan")
    gate = load(args.out/"gate.json")
    check(gate["passed"] and gate["plan"] == sha(args.out/"plan.json")
          and all(sha(args.out/(n+"-gate.npz")) == h for n,h in gate["archives"].items()), "bad gate")
    arms = schedules(read_csv(Path("docs/m/M4-S2-call-reference.csv")), plan)
    folder = args.out/"recheck"
    folder.mkdir(exist_ok=True)
    spec = dict(plan=gate["plan"], gate=sha(args.out/"gate.json"), code=sha(Path(__file__)),
                position=0, cache_source="B0", cache_length=100, arms=arms,
                diagnostic_only=["boundary_102"], groups=[list(g) for g in GROUPS])
    if (folder/"branch_plan.json").exists():
        check(load(folder/"branch_plan.json") == spec, "changed replay plan")
    else:
        write_json(folder/"branch_plan.json", spec)
    check(not (folder/"branch_replay.json").exists(), "replay already complete")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    net, _, step, kind = v.runner.m2.load_fp(args.trial/"run/selected_fp.pt", args.manifest, 24, "cpu")
    check((step, kind) == (100000, "model"), "wrong checkpoint")
    net.load_state_dict(torch.load(args.trial/"w4-g64/model/weights_w4.pt",
                                   map_location="cpu", weights_only=True))
    net.eval().cuda()
    case = cases[0]
    path = v.runner.checked_path(args.data_root, volumes[case["record_index"]], verify_hash=True)
    meta, mask, zf, obs, _ = v.runner.read_case(case, path)
    v.check_reference(meta, case, plan)
    p = Path(meta["noise_file"])
    bank = np.load(p, allow_pickle=False)
    check(sha(p) == case["noise_sha256"] and np.array_equal(bank, v.runner.draw_noise(1,1,mask.shape)),
          "different noise")
    inputs = obs.cuda(), mask.cuda(), v.cosine_alpha_bar(1000,"cuda"), torch.from_numpy(bank).cuda()
    scales = v.scale_sequence(load(args.frozen))
    cache, evidence = [], {}
    with v.runner.LoggedInputs(net) as hooks:
        check(len(hooks.layers) == 55 and len(scales) == 120
              and all(s.keys() == hooks.layers.keys() for s in scales), "missing sites or scales")
        for name, bits in arms.items():
            calls = []

            def record(module, args, prediction):
                if name == "B0" and len(calls) < 100:
                    cache.append((args[0].clone(), prediction.clone()))
                calls.append(hooks.mode)

            handle = net.register_forward_hook(record)
            try:
                full = c.branch_sample(net, hooks, scales, bits, *inputs)
            finally:
                handle.remove()
            result, first = full
            check(calls == bits and len(cache) == 100 and float(result.scale) == case["acs_scale"]
                  and np.array_equal(zf, result.zero_filled.cpu().numpy()), "wrong full replay")
            check_saved(args, name, result, first)
            calls.clear()
            handle = net.register_forward_hook(lambda *unused: calls.append(hooks.mode))
            try:
                cached = c.branch_sample(net, hooks, scales, bits, *inputs, cache=cache)
            finally:
                handle.remove()
            prefix = c.capacity(bits, len(cache))
            check(calls == bits[prefix:], "wrong number or precision of live calls")
            verify_pair(full, cached)
            evidence[name] = dict(prefix=prefix, live=len(calls), coarse=c.fingerprint(result.coarse),
                                  first_refine=c.fingerprint(first), refined=c.fingerprint(result.image))
            print(name, "matched", prefix, "cached and", len(calls), "live", flush=True)
            del full, cached, first, result
    verify_groups(evidence)
    write_json(folder/"branch_replay.json", dict(passed=True, plan=sha(folder/"branch_plan.json"),
                                                evidence=evidence))


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    args = v.parse()
    check(args.action == "run", "use run with the existing C12F0 output")
    run(args)
