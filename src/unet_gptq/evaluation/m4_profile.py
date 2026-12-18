"""M4-1. Profile A4/A8 epsilon error on the frozen W4 reference trajectory.

Use the original brain stage package on PYTHONPATH. Only train calibration cases are sampled.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import yaml

from brain_ddpm_scratch_v1 import reconstruct as m2
from brain_ddpm_scratch_v1.data import checked_path
from brain_ddpm_scratch_v1.train import digest
from unet_gptq.diffusion.brain_coarse_refine import COARSE_STEPS, REFINE_STEPS, coarse_refine, draw_noise
from unet_gptq.train.brain_fp import DEFAULT_PROTOCOL
from unet_gptq.quantization.activation import ActivationInputs, BACKEND

CALLS = COARSE_STEPS + REFINE_STEPS
BUDGET = 12


def save_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def profile_case(net, inputs, observed, mask, **options):
    """Probe both precisions at each (x, t). Only W4-ref advances the sampler."""
    errors = []

    def denoise(x, t):
        inputs.mode = "reference"
        ref = net(x, t)
        ref64 = ref.double()
        pair = []
        for bits in (4, 8):
            inputs.mode = bits
            prediction = net(x, t)
            if prediction.shape != ref.shape:
                raise ValueError(f"A{bits} epsilon shape differs from W4-ref")
            # Sum across both channels and the full spatial grid, without normalization.
            pair.append((prediction.double() - ref64).square().sum())
        errors.append(torch.stack([*pair, ref64.square().sum()]))
        inputs.mode = "reference"
        return ref

    result = coarse_refine(denoise, observed, mask, **options)
    if len(errors) != CALLS:
        raise ValueError(f"Expected {CALLS} calls, got {len(errors)}")
    return result, torch.stack(errors).cpu()


def rank_calls(errors, schedule):
    """One equal vote per calibration case. Break ties by earlier call index."""
    if (errors.ndim != 3 or not errors.shape[0] or errors.shape[1:] != (CALLS, 2)
            or len(schedule) != CALLS or not torch.isfinite(errors).all() or (errors < 0).any()):
        raise ValueError("Invalid calibration squared errors or call schedule")
    gains = (errors[:, :, 0] - errors[:, :, 1]).mean(dim=0).tolist()
    averages = errors.mean(dim=0).tolist()
    order = sorted(range(CALLS), key=lambda j: (-gains[j], j))
    ranks = {j: rank for rank, j in enumerate(order, 1)}
    rows = []
    for j, (stage, t) in enumerate(schedule):
        rows.append(dict(call_index=j, call_number=j + 1, stage=stage,
                         stage_call_number=j + 1 if stage == "coarse" else j + 1 - COARSE_STEPS,
                         t=t, mean_E4=averages[j][0], mean_E8=averages[j][1],
                         S_j=gains[j], rank=ranks[j], selected_a8=ranks[j] <= BUDGET))
    return rows, sorted(order[:BUDGET])


def calibration_inputs(args, protocol, cfg, w4):
    provenance = w4["calibration"]
    cases = provenance["cases"]
    volumes = json.loads(args.manifest.read_text())["volumes"]
    train = [v for v in volumes if v["split"] == "train"]
    held_out = {v["group_id"] for v in volumes if v["split"] != "train"}
    indices = protocol["calibration_records"]
    if (protocol["sampler"] != "coarse_refine" or protocol["coarse_samples"] != 1
            or provenance["samples"] != 1 or provenance["manifest_sha256"] != digest(args.manifest)
            or provenance["seed"] != protocol["seed"] or provenance["sense_step"] != protocol["sense_step"]
            or provenance["acs_width"] != cfg["data"]["acs_width"]
            or provenance["acceleration"] != cfg["reconstruction"]["acceleration"]
            or not cases or [c["train_index"] for c in cases] != indices
            or any(type(i) is not int or not 0 <= i < len(train) for i in indices)
            or len({c["group_id"] for c in cases}) != len(cases)):
        raise ValueError("Calibration protocol differs from frozen W4")
    sources = []
    for case in cases:
        volume = train[case["train_index"]]
        if (volume["group_id"] in held_out or volume["group_id"] != case["group_id"]
                or volume["sha256"] != case["source_sha256"]
                or protocol["slice_index"] != case["slice_index"]
                or len(case["calls"]) != CALLS or case["calls"] != cases[0]["calls"]):
            raise ValueError(f"Invalid calibration case at train index {case['train_index']}")
        path = checked_path(args.data_root, volume, verify_hash=True)
        sources.append((case, volume, path))
    return sources


def calibration_pass(net, inputs, sources, provenance, alpha, *, profile):
    errors = []
    seed, acs = provenance["seed"], provenance["acs_width"]
    for case, volume, path in sources:
        shape = volume["kspace_shape"][-2:]
        mask = m2.cartesian_mask(shape, provenance["acceleration"], acs, seed, volume["encoding_ky"])
        noise = draw_noise(seed, 1, shape)
        if (hashlib.sha256(mask).hexdigest() != case["mask_sha256"]
                or hashlib.sha256(noise).hexdigest() != case["noise_array_sha256"]):
            raise ValueError("Mask or noise differs from W4 calibration")
        obs = m2.read_observation(path, case["slice_index"], mask).to(alpha.device)
        mask_t = torch.from_numpy(mask).to(alpha.device)
        options = dict(acs_width=acs, alpha_bar=alpha, samples=1, sense_step=provenance["sense_step"],
                       noise=torch.from_numpy(noise).to(alpha.device), diagnostics=False)
        if profile:
            result, pair = profile_case(net, inputs, obs, mask_t, **options)
            errors.append(pair)
        else:
            result = coarse_refine(net, obs, mask_t, **options)
        if [[r["stage"], r["t"]] for r in result.trace] != case["calls"]:
            raise ValueError("Calibration call schedule differs from W4")
        print(f"{'Profile' if profile else 'Observe'} train {case['train_index']} complete", flush=True)
        del result, obs, mask_t, options, noise
    if profile:
        return torch.stack(errors)


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    protocol = yaml.safe_load(args.protocol.read_text())
    cfg = yaml.safe_load((args.trial / "local.yaml").read_text())
    artifact = args.trial / "w4-g64/model"
    w4 = json.loads((artifact / "manifest.json").read_text())
    fp = args.trial / "run/selected_fp.pt"
    weights = artifact / "weights_w4.pt"
    if (w4["method"] != "gptq" or w4["weight_bits"] != 4 or w4["activation_quantization"]
            or w4["format"] != "dequantized_state_dict" or digest(weights) != w4["w4_checkpoint_sha256"]
            or digest(fp) != protocol["selected_fp_sha256"]
            or w4["fp_checkpoint_sha256"] != protocol["selected_fp_sha256"]):
        raise ValueError("Expected the original GPTQ W4 artifact and its frozen FP source")
    sources = calibration_inputs(args, protocol, cfg, w4)
    provenance = w4["calibration"]
    schedule = provenance["cases"][0]["calls"]
    net, alpha, step, kind = m2.load_fp(fp, args.manifest, provenance["acs_width"], args.device)
    if (step, kind) != (100000, "model"):
        raise ValueError("Expected the regular 100k model")
    net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"), strict=True)
    net.eval()
    with ActivationInputs(net) as inputs:
        if {name + ".weight" for name in inputs.layers} != set(w4["quantized_parameters"]):
            raise ValueError("Activation sites differ from the GPTQ layer list")
        calibration_pass(net, inputs, sources, provenance, alpha, profile=False)
        inputs.freeze()
        data = calibration_pass(net, inputs, sources, provenance, alpha, profile=True)
    errors = data[:, :, :2]
    if not torch.isfinite(data).all() or (data[:, :, 2] <= 0).any():
        raise ValueError("Invalid W4 reference energy or squared errors")

    rows, selected = rank_calls(errors, schedule)
    details = []
    for (case, volume, _), pairs in zip(sources, data.tolist()):
        index = case["train_index"]
        pixels = math.prod(volume["kspace_shape"][-2:])
        for row, (e4, e8, ref_energy) in zip(rows, pairs):
            details.append(dict(train_index=index, slice_index=protocol["slice_index"],
                                call_index=row["call_index"], stage=row["stage"], t=row["t"],
                                pixels=pixels, E4=e4, E8=e8, E4_minus_E8=e4 - e8,
                                ref_energy=ref_energy, mse_gain=(e4 - e8) / pixels))
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "per_case.csv", details)
    write_csv(args.out / "sensitivity.csv", rows)
    calibration_file = args.out / "activation_calibration.json"
    save_json(calibration_file, dict(
        w4_sha256=w4["w4_checkpoint_sha256"], manifest_sha256=provenance["manifest_sha256"],
        sites=len(inputs.layers), scales=inputs.scales, zero_point=0, method="static per-layer absmax",
        cases=[{k: c[k] for k in ("train_index", "slice_index", "source_sha256", "mask_sha256",
                                   "noise_array_sha256")} for c in provenance["cases"]]))
    # Keep the frozen policy compatible with brain_activation.py --integer-policy.
    save_json(args.out / "policy.json", dict(
        experiment="M4-1", backend=BACKEND, w4_sha256=w4["w4_checkpoint_sha256"],
        w4_manifest_sha256=digest(artifact / "manifest.json"), manifest_sha256=provenance["manifest_sha256"],
        protocol=protocol, calibration_records=protocol["calibration_records"], stage_t=schedule,
        calibration="static per-layer absmax", scales=inputs.scales, zero_point=0,
        integer_bounds={"4": [-8, 7], "8": [-128, 127]}, trajectory="W4-ref FP32 activations",
        score="mean_calib(sum((eps_A4-eps_ref)^2) - sum((eps_A8-eps_ref)^2))",
        activation_calibration_sha256=digest(calibration_file),
        train_source_sha256=[c["source_sha256"] for c in provenance["cases"]],
        selected_calls=[dict(call0=j, call1=j+1, stage=schedule[j][0], t=schedule[j][1]) for j in selected],
        per_case_sha256=digest(args.out / "per_case.csv"), sensitivity_sha256=digest(args.out / "sensitivity.csv"),
        sensitivity=[r["S_j"] for r in rows], tie_break="ascending call_index",
        budget=BUDGET, b1_calls_zero_based=selected, device=args.device, torch_version=str(torch.__version__)))
    for j in selected:
        row = rows[j]
        print(f"Call {j + 1:3d}  {row['stage']}  t={row['t']:3d}  S_j={row['S_j']:.8g}  rank={row['rank']}")
    if any(rows[j]["S_j"] <= 0 for j in selected):
        print("Warning: the fixed top-12 budget includes calls with nonpositive mean gain.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--trial", type=Path, default=Path("scratch/brain-data/local-100k"))
    parser.add_argument("--manifest", type=Path, default=Path("scratch/brain-data/cohort/manifest.json"))
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--out", required=True, type=Path, help="New directory for the M4-1 profile")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
