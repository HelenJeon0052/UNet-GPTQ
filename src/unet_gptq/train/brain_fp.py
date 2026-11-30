"""Run the frozen five-slice FP comparison on a mounted brain stage volume."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import torch
import yaml

from brain_ddpm_scratch_v1 import reconstruct as m2
from brain_ddpm_scratch_v1.config import load_config, volume_path
from brain_ddpm_scratch_v1.data import checked_path
from brain_ddpm_scratch_v1.select_fp import selected_fp_path
from brain_ddpm_scratch_v1.train import digest
from unet_gptq.diffusion.brain_coarse_refine import COARSE_STEPS, REFINE_STEPS, coarse_refine, draw_noise


METRICS = ("magnitude_nmse", "complex_nmse", "sampled_kspace_relative")
DEFAULT_PROTOCOL = Path(__file__).resolve().parents[3] / "configs/brain-coarse-refine.yaml"


def file_noise(out, replay_dir, seed, samples, shape):
    name = f"noise-pcg64-seed{seed}-K{samples}-{shape[0]}x{shape[1]}.npy"
    path = (replay_dir or out) / name
    if not replay_dir and not path.exists():
        with path.open("xb") as f:
            np.save(f, draw_noise(seed, samples, shape), allow_pickle=False)
    return path, np.load(path, mmap_mode="c", allow_pickle=False)


def metrics(source, idx, x, sens, scale, observed, mask):
    ref = m2.score_reference(source, idx, x, sens, scale)
    y = observed / scale
    ref["sampled_kspace_relative"] = float((m2.encode(x, sens, mask) - y).norm() / y.norm())
    return ref


def load_source(cfg, protocol, weight_kind, device):
    paths = cfg["paths"]
    acs = cfg["data"]["acs_width"]
    if weight_kind == "ema":
        fp = volume_path(cfg, protocol["ema_checkpoint"])
        fp_hash = digest(fp)
        if fp_hash != protocol["ema_sha256"]:
            raise ValueError("100k EMA file does not match the pinned SHA-256")
        artifact = torch.load(fp, map_location="cpu", weights_only=True)
        selection = {key: artifact[key] for key in (
            "step", "weight_kind", "source_checkpoint", "source_sha256", "val_epsilon_mse")}
        selection["sha256"] = fp_hash
        if digest(paths["run_dir"] / "latest_step_100000.pt") != selection["source_sha256"]:
            raise ValueError("100k source snapshot SHA-256 mismatch")
        del artifact
    else:
        fp = selected_fp_path(paths["run_dir"])
        fp_hash = digest(fp)
        if fp_hash != protocol["selected_fp_sha256"]:
            raise ValueError("selected_fp.pt does not match the pinned FP SHA-256")
        selection = json.loads((fp.parent / "fp_selection.json").read_text())
    if (selection["step"], selection["weight_kind"], selection["source_checkpoint"]) != (
        100000, weight_kind, "latest_step_100000.pt"
    ):
        raise ValueError("Unexpected selected checkpoint provenance")
    net, alpha, step, kind = m2.load_fp(fp, paths["manifest"], acs, device)
    if (step, kind, len(alpha)) != (100000, weight_kind, 1000):
        raise ValueError("Unexpected brain prior or training schedule")
    return fp, selection, net, alpha


@torch.inference_mode()
def run(args):
    cfg = load_config(args.config)
    protocol = yaml.safe_load(args.protocol.read_text())
    mode = args.sampler or protocol["sampler"]
    if mode not in ("ddim", "coarse_refine") or protocol["split"] != "val":
        raise ValueError("Expected a validation FP protocol with a known sampler")
    seed, samples = protocol["seed"], protocol["coarse_samples"]
    if args.noise_dir and mode != "coarse_refine":
        raise ValueError("--noise-dir is for coarse_refine innovations")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    paths = cfg["paths"]
    rc = cfg["reconstruction"]
    acs = cfg["data"]["acs_width"]
    fp, selection, net, alpha = load_source(cfg, protocol, args.weight_kind, args.device)
    fp_hash = selection["sha256"]
    step, kind = selection["step"], selection["weight_kind"]
    checkpoint, checkpoint_hash = fp, fp_hash
    if args.w4_dir:
        folder = volume_path(cfg, args.w4_dir)
        manifest = json.loads((folder / "manifest.json").read_text())
        checkpoint = folder / "weights_w4.pt"
        checkpoint_hash = digest(checkpoint)
        if (manifest["fp_checkpoint_sha256"], manifest["w4_checkpoint_sha256"], manifest["weight_bits"],
            manifest["format"], manifest["method"], manifest["activation_quantization"]) != (
                fp_hash, checkpoint_hash, 4, "dequantized_state_dict", "gptq", False):
            raise ValueError("W4 source, format or checkpoint hash mismatch")
        net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    manifest_hash = digest(paths["manifest"])
    volumes = [v for v in json.loads(paths["manifest"].read_text())["volumes"] if v["split"] == "val"]
    baseline = volume_path(cfg, protocol["mask_dir"])
    replay = volume_path(cfg, args.noise_dir) if args.noise_dir else None
    out = volume_path(cfg, args.out)
    records = [protocol["setup_record"], *protocol["evaluation_records"]]
    if len(records) != len(set(records)) or not protocol["evaluation_records"]:
        raise ValueError("Setup and evaluation records must be distinct")
    if any(type(i) is not int or not 0 <= i < len(volumes) for i in records):
        raise ValueError("Validation record index outside the manifest")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    idx = protocol["slice_index"]
    rows, checks = [], []
    for ri in records:
        v = volumes[ri]
        source = checked_path(paths["data_root"], v)
        mask_file = baseline / f"val{ri}-s{idx}.npz"
        with np.load(mask_file, allow_pickle=False) as saved:
            mask = m2.binary_mask(saved["mask"], v["kspace_shape"][-2:])
            prior = json.loads(saved["metadata"].item())
        mask_sha = hashlib.sha256(mask.tobytes()).hexdigest()
        if (prior["record_index"], prior["slice_index"], prior["split"], prior["mask_sha256"],
            prior["manifest_sha256"], prior["source_sha256"]) != (ri, idx, "val", mask_sha, manifest_hash, v["sha256"]):
            raise ValueError(f"Mismatch in baseline case or mask: {mask_file}")
        observed = m2.read_observation(source, idx, mask).to(args.device)
        mask_tensor = torch.from_numpy(mask).to(args.device)
        common = dict(acs_width=acs, alpha_bar=alpha)
        arrays = {}
        meta = dict(record_index=ri, slice_index=idx, split="val", role="setup" if ri == records[0] else "evaluation",
                    source=v["path"], source_sha256=v["sha256"], manifest_sha256=manifest_hash,
                    checkpoint_sha256=checkpoint_hash, source_fp_sha256=fp_hash,
                    precision="gptq_w4" if args.w4_dir else "fp32",
                    step=step, weight_kind=kind, seed=seed, sampler=mode,
                    mask_sha256=mask_sha, mask_file=str(mask_file), fft="centered-ortho", acs_width=acs)
        if mode == "coarse_refine":
            noise_path, bank = file_noise(out, replay, seed, samples, mask.shape)

            def sample(draws):
                return coarse_refine(net, observed, mask_tensor, samples=samples, noise=draws,
                                     sense_step=protocol["sense_step"], **common)

            result = sample(bank)
            trace, sens, scale = result.trace, result.sensitivity, result.scale
            images = dict(zero_filled=result.zero_filled, coarse=result.coarse, refined=result.image)
            calls = {stage: sum(row["stage"] == stage for row in trace) for stage in ("coarse", "refine")}
            if calls != {"coarse": COARSE_STEPS * samples, "refine": REFINE_STEPS}:
                raise RuntimeError(f"Unexpected U-Net calls: {calls}")
            meta.update(calls=calls, noise_file=str(noise_path), noise_sha256=digest(noise_path),
                        initial_draw_indices=[(1 + COARSE_STEPS) * k for k in range(samples)], coarse_samples=samples,
                        sense_step=protocol["sense_step"], dc="proposal - step * A_adj(A(proposal)-target)",
                        reverse_variance="respaced FIXED_LARGE beta; zero applied at coarse t=0 and all refine calls",
                        refine_input="arithmetic mean of final post-DC coarse states", clip_x0=[-1, 1])
            if args.verify_repeat:
                regenerated = draw_noise(seed, samples, mask.shape)
                if not np.array_equal(regenerated, bank):
                    raise AssertionError("Regenerated seed does not reproduce the saved noise bank")
                repeat = sample(regenerated)
                if (not torch.equal(result.coarse, repeat.coarse) or not torch.equal(result.image, repeat.image)
                        or trace != repeat.trace):
                    raise AssertionError("Repeat FP image or trace differs")
                checks.append(dict(record_index=ri, noise_arrays_equal=True, coarse_equal=True,
                                   final_equal=True, trace_equal=True))
                del repeat, regenerated
        else:
            opts = dict(seed=seed, nfe=rc["nfe"], dc_strength=rc["dc_strength"],
                        start_timestep=rc.get("start_timestep"), **common)
            image, trace, sens, scale = m2.reconstruct(net, observed, mask_tensor, **opts)
            images = dict(zero_filled=m2.adjoint(observed/scale, sens, mask_tensor), ddim=image)
            meta.update(calls={"ddim": len(trace)}, start_timestep=opts["start_timestep"], dc_strength=rc["dc_strength"])
            if args.verify_repeat:
                again, trace2, _, _ = m2.reconstruct(net, observed, mask_tensor, **opts)
                if not torch.equal(again, image) or trace2 != trace:
                    raise AssertionError("DDIM repeat differs")
                checks.append(dict(record_index=ri, final_equal=True, trace_equal=True))
        meta.update(trace=trace, acs_scale=float(scale), training_timesteps=len(alpha))
        for stage, image in images.items():
            values = metrics(source, idx, image, sens, scale, observed, mask_tensor)
            rows.append(dict(record_index=ri, slice_index=idx, role=meta["role"], stage=stage, **values))
            arrays[stage] = image.cpu().numpy()
        with (out / f"val{ri}-s{idx}.npz").open("xb") as f:
            np.savez(f, **arrays, mask=mask, metadata=np.asarray(json.dumps(meta, allow_nan=False)))
        print(f"{mode} val{ri}-s{idx}: {meta['calls']}, magnitude NMSE={rows[-1]['magnitude_nmse']:.6g}", flush=True)

    averages = {}
    for stage in images:
        group = [r for r in rows if r["role"] == "evaluation" and r["stage"] == stage]
        averages[stage] = {metric: mean(r[metric] for r in group) for metric in METRICS}
    with (out / "metrics.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
        for stage, values in averages.items():
            writer.writerow(dict(role="evaluation_mean", stage=stage, **values))
    summary = dict(sampler=mode, checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_hash,
                   precision=meta["precision"], selection=selection, protocol=protocol, argv=sys.argv,
                   manifest_sha256=manifest_hash, device=args.device, torch_version=str(torch.__version__),
                   evaluation_means=averages, repeat_checks=checks)
    if mode == "coarse_refine":
        summary["coarse_model_timesteps_per_sample"] = [
            call["t"] for call in trace if call["stage"] == "coarse" and call["sample"] == 0]
        summary["refine_model_timesteps"] = [call["t"] for call in trace if call["stage"] == "refine"]
        summary["calls_per_slice_per_run"] = calls
        summary["reverse_variance"] = meta["reverse_variance"]
    with (out / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True, help="M0/M2 volume YAML")
    p.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    p.add_argument("--sampler", choices=["ddim", "coarse_refine"])
    p.add_argument("--weight-kind", choices=["model", "ema"], default="model")
    p.add_argument("--w4-dir", help="Evaluate the GPTQ artifact derived from the selected weight kind")
    p.add_argument("--out", required=True, help="Fresh output directory on the mounted volume")
    p.add_argument("--noise-dir", help="Read the actual .npy innovations from a previous coarse_refine run")
    p.add_argument("--verify-repeat", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    run(p.parse_args())


if __name__ == "__main__":
    main()
