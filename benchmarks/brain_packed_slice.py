"""Paired full-slice CUDA latency and quality for an exported brain GPTQ model."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from brain_ddpm_scratch_v1 import reconstruct as m2
from brain_ddpm_scratch_v1.config import load_config, volume_path
from brain_ddpm_scratch_v1.data import checked_path
from brain_ddpm_scratch_v1.train import digest
from unet_gptq.diffusion.brain_coarse_refine import coarse_refine
from unet_gptq.train.brain_fp import DEFAULT_PROTOCOL, METRICS, file_noise, load_source, metrics


class W4Layer(nn.Module):
    """Two implementations of the same symmetric GPTQ weight, with identical bias rounding."""

    def __init__(self, layer, grid, group, saved_weight):
        super().__init__()
        self.is_conv = isinstance(layer, nn.Conv2d)
        if self.is_conv:
            if layer.groups != 1 or layer.padding_mode != "zeros" or layer.dilation != (1, 1):
                raise ValueError("Unsupported convolution")
            self.kernel = layer.kernel_size
            self.stride = layer.stride
            self.padding = layer.padding
        codes = grid["codes"].flatten(1)
        n, k = codes.shape
        groups = grid["group_index"]
        scales = grid["scales"]
        if (codes.min() < -8 or codes.max() > 7 or grid["zero_points"].any()
                or group not in (32, 64, 128, 256) or not torch.equal(groups, torch.arange(k) // group)
                or not torch.equal(codes.float() * scales[:, groups], saved_weight.flatten(1))):
            raise ValueError("Invalid GPTQ grid or weight mismatch")
        self.n, self.k, self.group = n, k, group
        self.padded_k = math.ceil(k / group) * group
        self.padded_n = math.ceil(n / 8) * 8
        scale = scales.to(device="cuda", dtype=torch.bfloat16)
        self.weight = (codes.cuda().float() * scale.float()[:, groups.cuda()]).bfloat16().reshape_as(layer.weight)
        self.bias = layer.bias.detach().bfloat16() if layer.bias is not None else None
        self.codes = codes.cuda()
        self.scale = scale
        self.use_packed = False
        self.calls = 0

    def pack(self):
        # Pad with signed zero. The final partial GPTQ group keeps its original scale.
        codes = F.pad(self.codes, (0, self.padded_k - self.k, 0, self.padded_n - self.n))
        unsigned = (codes + 8).byte()
        nibbles = (unsigned[:, ::2] << 4) | unsigned[:, 1::2]
        self.tiles = torch.ops.aten._convert_weight_to_int4pack(nibbles, 2)
        scale = F.pad(self.scale, (0, 0, 0, self.padded_n - self.n), value=1)
        self.scale_zero = torch.stack((scale.T, torch.zeros_like(scale.T)), dim=-1).contiguous()
        if self.tiles.nbytes * 2 != self.padded_n * self.padded_k:
            raise RuntimeError("Packed storage size mismatch")
        del self.codes, self.scale

    def patch_rows(self, x):
        if self.is_conv:
            ph, pw = self.padding
            if ph or pw:
                x = F.pad(x, (pw, pw, ph, ph))
            kh, kw = self.kernel
            patches = x.unfold(2, kh, self.stride[0]).unfold(3, kw, self.stride[1])
            b, _, h, w = patches.shape[:4]
            rows = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, self.k)
            shape = (b, h, w)
        else:
            rows = x.reshape(-1, self.k)
            shape = x.shape[:-1]
        if self.k != self.padded_k:
            rows = F.pad(rows, (0, self.padded_k - self.k))
        return rows.contiguous(), shape

    def packed_mm(self, rows):
        return torch.ops.aten._weight_int4pack_mm(rows, self.tiles, self.group, self.scale_zero)

    def output_layout(self, out, shape):
        out = out[:, :self.n]
        if self.is_conv:
            return out.reshape(*shape, self.n).permute(0, 3, 1, 2).contiguous()
        return out.reshape(*shape, self.n)

    def packed_product(self, x):
        rows, shape = self.patch_rows(x)
        return self.output_layout(self.packed_mm(rows), shape)

    def forward(self, x):
        x = x.bfloat16()
        if self.use_packed:
            out = self.packed_product(x)
        elif self.is_conv:
            out = F.conv2d(x, self.weight, stride=self.stride, padding=self.padding)
        else:
            out = F.linear(x, self.weight)
        self.calls += 1
        if self.bias is not None:
            out = out + (self.bias[None, :, None, None] if self.is_conv else self.bias)
        return out


def prepare(net, directory, selection):
    manifest = json.loads((directory / "manifest.json").read_text())
    checkpoint, sidecar = directory / "weights_w4.pt", directory / "quantization.pt"
    if (digest(checkpoint), digest(sidecar), selection["sha256"], 4) != (
            manifest["w4_checkpoint_sha256"], manifest["quantization_parameters_sha256"],
            manifest["fp_checkpoint_sha256"], manifest["weight_bits"]):
        raise ValueError("W4 artifact hash or precision mismatch")
    grids = torch.load(sidecar, weights_only=True, map_location="cpu")
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    net.load_state_dict(state, strict=True)
    targets = {name + ".weight": layer for name, layer in net.named_modules()
               if isinstance(layer, (nn.Conv2d, nn.Linear))}
    if set(grids) != set(targets) or set(grids) != set(manifest["quantized_parameters"]):
        raise ValueError("Incomplete W4 layer coverage")
    # Preserve FP32 sinusoidal frequencies. All learned denoiser operations use BF16.
    frequencies = net.time_embedding.frequencies
    net.bfloat16()
    net.time_embedding.frequencies = frequencies
    layers = {}
    for name, layer in targets.items():
        config = manifest["layers"][name]["config"]
        if not config["symmetric"] or config["bits"] != 4:
            raise ValueError("Expected a symmetric 4-bit grid")
        wrapped = W4Layer(layer, grids[name], config["group_size"], state[name])
        net.set_submodule(name.removesuffix(".weight"), wrapped)
        layers[name] = wrapped

    torch.cuda.synchronize()
    start = perf_counter()
    for layer in layers.values():
        layer.pack()
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    checks = {}
    generator = torch.Generator(device="cuda").manual_seed(71)
    for name, layer in layers.items():
        shape = (1, layer.weight.shape[1], 13, 17) if layer.is_conv else (1, layer.k)
        x = torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator)
        layer.use_packed = False
        reference = layer(x).float()
        layer.use_packed = True
        value = layer(x).float()
        err = float((value - reference).norm() / reference.norm().clamp_min(1e-12))
        if not err < 0.02:
            raise RuntimeError(f"{name}: packed operator relative L2 = {err}")
        checks[name] = dict(relative_l2=err, n=layer.n, k=layer.k,
                            padded_n=layer.padded_n, padded_k=layer.padded_k)
    return layers, manifest, seconds, checks


def write_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


@torch.inference_mode()
def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cfg = load_config(args.config)
    protocol = yaml.safe_load(DEFAULT_PROTOCOL.read_text())
    paths = cfg["paths"]
    out = volume_path(cfg, args.out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    _, selection, net, alpha = load_source(cfg, protocol, args.weight_kind, "cuda")
    layers, manifest, seconds, checks = prepare(net, volume_path(cfg, args.artifact), selection)
    summary = dict(weight_kind=args.weight_kind, source=selection,
                   w4_sha256=manifest["w4_checkpoint_sha256"], grid_sha256=manifest["quantization_parameters_sha256"],
                   packing_seconds=seconds, layer_checks=checks, protocol=protocol, repeats=args.repeats,
                   torch_version=str(torch.__version__), cuda_build=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                   precision="BF16 denoiser, FP32 sinusoid and sampler states, complex64 centered/ortho SENSE",
                   timer="synchronized wall time; GPU-resident y/mask/noise, ACS calibration through final DC; no diagnostic residual FFTs, scoring or I/O",
                   packed_operator="aten::_weight_int4pack_mm", warmup="one full trajectory per route and observed shape")
    write_json(out / "setup.json", summary)
    print(f"{args.weight_kind}: verified and packed {len(layers)} layers in {seconds:.4f}s", flush=True)
    base = volume_path(cfg, args.baseline)
    manifest_hash = digest(paths["manifest"])
    volumes = [v for v in json.loads(paths["manifest"].read_text())["volumes"] if v["split"] == "val"]
    idx = protocol["slice_index"]
    rows, warmed = [], set()
    modes = ("dense_bf16", "packed_int4")

    def denoise(x, t):
        return net(x.bfloat16(), t).float()

    for seq, ri in enumerate([protocol["setup_record"], *protocol["evaluation_records"]]):
        v = volumes[ri]
        path = checked_path(paths["data_root"], v)
        with np.load(base / f"val{ri}-s{idx}.npz", allow_pickle=False) as archive:
            prior = json.loads(archive["metadata"].item())
            mask = m2.binary_mask(archive["mask"], v["kspace_shape"][-2:])
        noise_path, cpu_noise = file_noise(out, base, protocol["seed"], protocol["coarse_samples"], mask.shape)
        if (prior["record_index"], prior["slice_index"], prior["source_sha256"], prior["manifest_sha256"],
            prior["mask_sha256"], prior["noise_sha256"]) != (
                ri, idx, v["sha256"], manifest_hash, hashlib.sha256(mask).hexdigest(), digest(noise_path)):
            raise ValueError("Case, noise or mask differs from frozen FP run")
        y = m2.read_observation(path, idx, mask).cuda()
        m = torch.from_numpy(mask).cuda()
        opts = dict(acs_width=cfg["data"]["acs_width"], samples=protocol["coarse_samples"], alpha_bar=alpha,
                    sense_step=protocol["sense_step"], noise=torch.from_numpy(cpu_noise).cuda(), diagnostics=False)

        def sample(mode):
            for layer in layers.values():
                layer.use_packed = mode == "packed_int4"
                layer.calls = 0
            torch.cuda.synchronize()
            start = perf_counter()
            result = coarse_refine(denoise, y, m, **opts)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            counts = {name: layer.calls for name, layer in layers.items()}
            if set(counts.values()) != {120} or [e["t"] for e in result.trace] != [e["t"] for e in prior["trace"]]:
                raise RuntimeError("Unexpected layer coverage or timestep sequence")
            return result, elapsed, counts

        data = dict(record_index=ri, slice_index=idx, source=v["path"], source_sha256=v["sha256"],
                    mask_sha256=prior["mask_sha256"], noise_sha256=prior["noise_sha256"], record_order=[],
                    runs={mode: [] for mode in modes}, layer_calls_per_run={}, scores={})
        outputs = {}
        shape = tuple(y.shape)
        if shape not in warmed:
            for mode in modes:
                result, _, _ = sample(mode)
                del result
            warmed.add(shape)
        for repeat in range(1 if seq == 0 else args.repeats):
            for mode in (modes if (seq + repeat) % 2 == 0 else modes[::-1]):
                result, elapsed, counts = sample(mode)
                data["record_order"].append(mode)
                data["runs"][mode].append(elapsed)
                data["layer_calls_per_run"][mode] = counts
                if mode not in outputs:
                    outputs[mode] = result.image.cpu().numpy()
                    data["scores"][mode] = metrics(path, idx, result.image, result.sensitivity, result.scale, y, m)
                elif not np.array_equal(outputs[mode], result.image.cpu().numpy()):
                    raise RuntimeError("Output changed between timed repetitions")
                del result
            print(f"{args.weight_kind} val{ri} pair {repeat+1}: "
                  f"BF16 {data['runs'][modes[0]][-1]:.3f}s, INT4 {data['runs'][modes[1]][-1]:.3f}s", flush=True)
        direct = np.linalg.norm(outputs[modes[1]] - outputs[modes[0]]) / np.linalg.norm(outputs[modes[0]])
        row = dict(record_index=ri, role="setup" if seq == 0 else "evaluation", direct_relative_l2=float(direct))
        for mode in modes:
            row[mode + "_seconds"] = median(data["runs"][mode])
            row.update({mode + "_" + k: data["scores"][mode][k] for k in METRICS})
        row["dense_over_packed_speedup"] = row["dense_bf16_seconds"] / row["packed_int4_seconds"]
        for k in METRICS:
            row["delta_" + k] = row["packed_int4_" + k] - row["dense_bf16_" + k]
        rows.append(row)
        write_json(out / f"val{ri}-s{idx}.json", dict(data, **{"paired":row}))
        with (out / f"val{ri}-s{idx}.npz").open("xb") as f:
            np.savez(f, mask=mask, **outputs)
    with (out / "metrics.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    averages = {k:mean(r[k] for r in rows if r["role"] == "evaluation") for k in rows[0]
                if k not in ("role","record_index","dense_over_packed_speedup")}
    averages["dense_over_packed_speedup"] = averages["dense_bf16_seconds"] / averages["packed_int4_seconds"]
    write_json(out / "summary.json", dict(summary, evaluation_means=averages))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--weight-kind", choices=("model", "ema"), required=True)
    p.add_argument("--artifact", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--baseline", default="brain-data/local-100k/recon/coarse-refine-fp-seed1")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if args.repeats < 2:
        p.error("At least two timed repetitions required")
    run(args)
