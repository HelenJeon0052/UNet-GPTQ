"""Compare B0 and B1 on the frozen brain W4 model using FP32 fake quantization."""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
import yaml

from brain_ddpm_scratch_v1 import reconstruct as m2
from brain_ddpm_scratch_v1.data import checked_path
from brain_ddpm_scratch_v1.train import digest
from unet_gptq.diffusion.brain_coarse_refine import (
    COARSE_STEPS, REFINE_STEPS, coarse_refine, draw_noise,
)
from unet_gptq.quantization.activation import ActivationInputs, BACKEND
from unet_gptq.train.brain_fp import DEFAULT_PROTOCOL, METRICS, file_noise, metrics

CALLS = COARSE_STEPS + REFINE_STEPS


def save_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def trajectory(net, inputs, observation, options, promoted=(), rank=False):
    call = 0
    errors = []

    def denoise(x, t):
        nonlocal call
        inputs.mode = 8 if call in promoted else 4
        call += 1
        output = net(x, t)
        if rank:
            inputs.mode = "reference"
            reference = net(x, t)
            inputs.mode = 8
            a8 = net(x, t)
            norm = reference.norm().clamp_min(torch.finfo(reference.dtype).eps)
            errors.append(torch.stack(((output - reference).norm(), (a8 - reference).norm())) / norm)
        return output

    result = coarse_refine(denoise, *observation, **options)
    if call != CALLS:
        raise RuntimeError(f"Unexpected denoiser calls: {call}")
    return result, errors


def select_calls(errors, budget):
    if not 0 < budget < CALLS:
        raise ValueError(f"A8 budget must be between 1 and {CALLS - 1}")
    averages = torch.stack(errors).mean(0)
    if averages.shape != (CALLS, 2) or not torch.isfinite(averages).all():
        raise ValueError("Invalid calibration error table")
    gains = (averages[:, 0] - averages[:, 1]).tolist()
    order = sorted(range(CALLS), key=lambda i: (-gains[i], i))
    return sorted(order[:budget]), averages.tolist()


def measure(net, inputs, observation, options, selected):
    device = observation[0].device
    torch.cuda.synchronize(device)
    start_bytes = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    result, _ = trajectory(net, inputs, observation, options, selected)
    torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    return result, dict(seconds=seconds, start_mib=start_bytes / 2**20,
                        peak_mib=torch.cuda.max_memory_allocated(device) / 2**20)


def summarize(rows):
    summary = {}
    for policy in ("B0", "B1"):
        group = [r for r in rows if r["policy"] == policy]
        by_record = {}
        for row in group:
            by_record.setdefault(row["record"], []).append(row)
        values = {key: mean(mean(r[key] for r in repeats) for repeats in by_record.values())
                  for key in METRICS}
        values["seconds"] = mean(median(r["seconds"] for r in repeats) for repeats in by_record.values())
        values["peak_mib"] = max(r["peak_mib"] for r in group)
        summary[policy] = values
    summary["B1_minus_B0"] = {k: v - summary["B0"][k] for k, v in summary["B1"].items()}
    return summary


@torch.inference_mode()
def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    p = yaml.safe_load(args.protocol.read_text())
    cfg = yaml.safe_load((args.trial / "local.yaml").read_text())
    records = p["evaluation_records"]
    if (p["coarse_samples"] != 1 or len(set(records)) != len(records) or not records
            or p["setup_record"] in records or not 0 < args.budget < CALLS):
        raise ValueError("Invalid evaluation protocol or A8 budget")
    manifest_hash = digest(args.manifest)
    volumes = json.loads(args.manifest.read_text())["volumes"]
    train = [v for v in volumes if v["split"] == "train"]
    val = [v for v in volumes if v["split"] == "val"]
    artifact = args.trial / "w4-g64/model"
    w4 = json.loads((artifact / "manifest.json").read_text())
    fp = args.trial / "run/selected_fp.pt"
    weights = artifact / "weights_w4.pt"
    if (w4["fp_checkpoint_sha256"] != p["selected_fp_sha256"] or digest(fp) != p["selected_fp_sha256"]
            or digest(weights) != w4["w4_checkpoint_sha256"] or w4["weight_bits"] != 4
            or w4["format"] != "dequantized_state_dict"):
        raise ValueError("W4 or source FP checkpoint differs from the frozen experiment")
    calibration = w4["calibration"]["cases"]
    if (w4["calibration"]["manifest_sha256"] != manifest_hash
            or [c["train_index"] for c in calibration] != p["calibration_records"]
            or len({c["group_id"] for c in calibration}) != len(calibration)
            or {c["group_id"] for c in calibration} & {v["group_id"] for v in val}):
        raise ValueError("Calibration split or manifest mismatch")
    needed = [val[i] for i in records]
    if not args.integer_policy:
        needed += [train[c["train_index"]] for c in calibration]
    for volume in needed:
        checked_path(args.data_root, volume)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required to measure paired reconstruction time and GPU memory")
    acs = cfg["data"]["acs_width"]
    net, alpha, step, kind = m2.load_fp(fp, args.manifest, acs, "cuda")
    if (step, kind) != (100000, "model"):
        raise ValueError("Expected the regular 100k checkpoint")
    net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    args.out.mkdir(parents=True, exist_ok=False)
    idx, seed = p["slice_index"], p["seed"]
    options = dict(acs_width=acs, alpha_bar=alpha, samples=1, sense_step=p["sense_step"], diagnostics=False)

    def tensors(v, mask, noise):
        source = checked_path(args.data_root, v)
        return ((m2.read_observation(source, idx, mask).cuda(), torch.from_numpy(mask).cuda()),
                dict(options, noise=torch.from_numpy(noise).cuda()))

    def calibration_pass(inputs, ranking):
        errors = []
        for case in calibration:
            v = train[case["train_index"]]
            shape = v["kspace_shape"][-2:]
            mask = m2.cartesian_mask(shape, cfg["reconstruction"]["acceleration"], acs, seed, v["encoding_ky"])
            noise = draw_noise(seed, 1, shape)
            if (idx, v["sha256"], v["group_id"], hashlib.sha256(mask).hexdigest(), hashlib.sha256(noise).hexdigest()) != (
                    case["slice_index"], case["source_sha256"], case["group_id"], case["mask_sha256"], case["noise_array_sha256"]):
                raise ValueError("Calibration inputs differ from W4 provenance")
            obs, opts = tensors(v, mask, noise)
            if ranking:
                result, local = trajectory(net, inputs, obs, opts, rank=True)
                errors.append(torch.stack(local).cpu())
            else:
                result = coarse_refine(net, *obs, **opts)
            if [[r["stage"], r["t"]] for r in result.trace] != case["calls"]:
                raise ValueError("Calibration trajectory mismatch")
            del result, obs, opts
        return errors

    backend = BACKEND
    if args.integer_policy:
        from brain_integer import BACKEND as integer_backend, IntegerPolicy

        policy = json.loads(args.integer_policy.read_text())
        selected = policy["b1_calls_zero_based"]
        if (policy["backend"] != BACKEND or policy["w4_sha256"] != w4["w4_checkpoint_sha256"]
                or policy["manifest_sha256"] != manifest_hash or policy["protocol"] != p
                or policy["stage_t"] != calibration[0]["calls"] or policy["zero_point"] != 0
                or policy["integer_bounds"] != {"4": [-8, 7], "8": [-128, 127]}
                or len(set(selected)) != len(selected) or len(selected) != policy["budget"]
                or not all(type(i) is int and 0 <= i < CALLS for i in selected)):
            raise ValueError("Frozen policy differs from the paired experiment")
        sidecar = artifact / "quantization.pt"
        if digest(sidecar) != w4["quantization_parameters_sha256"]:
            raise ValueError("Integer grid checksum mismatch")
        grids = torch.load(sidecar, weights_only=True, map_location="cpu")
        engine = IntegerPolicy(net, grids, policy["scales"])
        backend = integer_backend
        save_json(args.out / "policy.json", dict(policy, backend=backend,
                  source_policy_sha256=digest(args.integer_policy), layer_relative_l2=engine.checks))
        context = nullcontext(engine)
    else:
        context = ActivationInputs(net)
    with context as inputs:
        if not args.integer_policy:
            if {name + ".weight" for name in inputs.layers} != set(w4["quantized_parameters"]):
                raise ValueError("Activation sites differ from GPTQ weight sites")
            calibration_pass(inputs, False)
            inputs.freeze()
            selected, scores = select_calls(calibration_pass(inputs, True), args.budget)
            save_json(args.out / "policy.json", dict(
                backend=BACKEND, w4_sha256=w4["w4_checkpoint_sha256"], manifest_sha256=manifest_hash,
                calibration_records=p["calibration_records"], protocol=p, calibration="static per-layer absmax",
                scales=inputs.scales, zero_point=0, integer_bounds={"4": [-8, 7], "8": [-128, 127]},
                budget=args.budget, b1_calls_zero_based=selected, stage_t=calibration[0]["calls"],
                relative_l2_columns=["A4", "A8"], calibration_mean_relative_l2=scores))
        print(f"Frozen B1 calls: {selected}", flush=True)
        rows = []
        baseline = args.trial / "recon/coarse-refine-fp-seed1"
        warmed = set()
        for ri in records:
            v = val[ri]
            with np.load(baseline / f"val{ri}-s{idx}.npz", allow_pickle=False) as data:
                mask = m2.binary_mask(data["mask"], v["kspace_shape"][-2:])
                prior = json.loads(data["metadata"].item())
            path, noise = file_noise(args.out, baseline, seed, 1, mask.shape)
            if (ri, idx, v["sha256"], manifest_hash, hashlib.sha256(mask).hexdigest(), digest(path)) != (
                    prior["record_index"], prior["slice_index"], prior["source_sha256"], prior["manifest_sha256"],
                    prior["mask_sha256"], prior["noise_sha256"]):
                raise ValueError("Evaluation inputs differ from the frozen FP run")
            obs, opts = tensors(v, mask, noise)
            shape = tuple(obs[0].shape)
            policies = [("B0", ()), ("B1", selected)]
            if shape not in warmed:
                for _, calls in policies:
                    trajectory(net, inputs, obs, opts, calls)
                warmed.add(shape)
            for repeat in range(3):
                for policy, calls in policies if (repeat + records.index(ri)) % 2 == 0 else reversed(policies):
                    result, cost = measure(net, inputs, obs, opts, calls)
                    if [(r["stage"], r["t"]) for r in result.trace] != [(r["stage"], r["t"]) for r in prior["trace"]]:
                        raise RuntimeError("Evaluation call schedule mismatch")
                    quality = metrics(checked_path(args.data_root, v), idx, result.image,
                                      result.sensitivity, result.scale, *obs)
                    rows.append(dict(record=ri, slice_index=idx, repeat=repeat + 1, policy=policy,
                                     a8_calls=len(calls), mask_sha256=prior["mask_sha256"],
                                     noise_sha256=prior["noise_sha256"], **cost, **quality))
                    del result
            del obs, opts
            print(f"Measured evaluation record {ri}", flush=True)
        with (args.out / "measurements.csv").open("x") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        save_json(args.out / "summary.json", dict(backend=backend, gpu=torch.cuda.get_device_name(),
                  torch_version=str(torch.__version__), cuda=torch.version.cuda, evaluation_records=records,
                  repeats=3, metrics=summarize(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Parent of manifest-relative HDF5 paths")
    parser.add_argument("--trial", type=Path, default=Path("scratch/brain-data/local-100k"))
    parser.add_argument("--manifest", type=Path, default=Path("scratch/brain-data/cohort/manifest.json"))
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--integer-policy", type=Path, help="Replay a frozen fake-quant policy with packed integer layers")
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    run(parser.parse_args())
