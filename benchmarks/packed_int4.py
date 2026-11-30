"""CUDA microbenchmark for a native packed-W4 / BF16 matrix multiplication.

Run standalone from the repository root. The default M,N,K match the
batch-one second time-embedding Linear in the 48-channel brain U-Net.
Activations are synthetic. Pass --artifact to use exported GPTQ grids.
"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch


def read_grid(directory, layer):
    manifest = json.loads((directory / "manifest.json").read_text())
    sidecar = directory / "quantization.pt"
    grid_hash = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    if grid_hash != manifest["quantization_parameters_sha256"] or manifest["weight_bits"] != 4:
        raise ValueError("Invalid GPTQ W4 sidecar")
    config = manifest["layers"][layer]["config"]
    grid = torch.load(sidecar, weights_only=True, map_location="cpu")[layer]
    codes = grid["codes"].flatten(1)
    scale = grid["scales"]
    group = config["group_size"]
    n, k = codes.shape
    if (not config["symmetric"] or group not in (32, 64, 128, 256) or k % group or n % 8
            or scale.shape != (n, k // group) or not torch.isfinite(scale).all()
            or not (scale > 0).all() or codes.min() < -8 or codes.max() > 7
            or grid["zero_points"].any() or not torch.equal(grid["group_index"], torch.arange(k) // group)):
        raise ValueError("Layer requires an aligned, symmetric, contiguous INT4 group layout")
    provenance = dict(layer=layer, original_shape=list(grid["codes"].shape), grid_sha256=grid_hash,
                      fp_checkpoint_sha256=manifest["fp_checkpoint_sha256"],
                      w4_checkpoint_sha256=manifest["w4_checkpoint_sha256"])
    return (codes + 8).to(device="cuda", dtype=torch.uint8), scale.cuda().bfloat16(), group, provenance


def capture_batch(operation, calls):
    # Capture many calls together so Python dispatch cannot starve small kernels.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            operation()
    return graph


def measure(graph, calls):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / calls


@torch.inference_mode()
def benchmark(args):
    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires a visible NVIDIA CUDA GPU.")
    if torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("The packed CUDA operator requires compute capability >= 8.0.")
    for op in ("_convert_weight_to_int4pack", "_weight_int4pack_mm"):
        if not hasattr(torch.ops.aten, op) or not torch._C._dispatch_has_kernel_for_dispatch_key(
            f"aten::{op}", "CUDA"
        ):
            raise RuntimeError(f"Installed PyTorch has no CUDA kernel for aten::{op}")

    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    options = dict(device="cuda", generator=generator)
    provenance = None
    if args.artifact:
        codes, scale, group, provenance = read_grid(args.artifact, args.layer)
        n, k = codes.shape
    else:
        n, k, group = args.n, args.k, args.group_size
    x = torch.randn((args.m, k), dtype=torch.bfloat16, **options)
    if not args.artifact:
        codes = torch.randint(16, (n, k), dtype=torch.uint8, **options)
        scale = (0.01 + torch.rand((n, k // group), **options) * 0.1).bfloat16()
    # The native kernel uses (unsigned_nibble - 8) * scale + offset.
    scale_zero = torch.stack((scale.T, torch.zeros_like(scale.T)), dim=-1).contiguous()
    nibbles = (codes[:, ::2] << 4) | codes[:, 1::2]
    packed = torch.ops.aten._convert_weight_to_int4pack(nibbles, 2)
    if packed.dtype != torch.int32 or packed.nbytes * 2 != k * n:
        raise RuntimeError("Unexpected packed layout or storage size")
    weight = ((codes.float() - 8) * scale.float().repeat_interleave(group, dim=1)).bfloat16()

    def packed_mm():
        return torch.ops.aten._weight_int4pack_mm(x, packed, group, scale_zero)

    def dense_mm():
        return torch.mm(x, weight.T)

    expected = dense_mm().float()
    actual = packed_mm().float()
    rel_error = float((actual - expected).norm() / expected.norm().clamp_min(1e-12))
    if not rel_error <= 0.02:
        raise RuntimeError(f"Packed output differs from the dense reference (relative L2 {rel_error:g})")

    operations = {"packed_int4": packed_mm, "dense_bf16": dense_mm}
    for _ in range(args.warmup):
        for op in operations.values():
            op()
    torch.cuda.synchronize()
    graphs = {name: capture_batch(op, args.calls) for name, op in operations.items()}
    for graph in graphs.values():
        graph.replay()  # Exclude graph instantiation and first replay from timing.
    torch.cuda.synchronize()
    samples = {name: [] for name in graphs}
    for i in range(args.repeats):
        order = list(graphs) if i % 2 == 0 else list(reversed(graphs))
        for name in order:
            samples[name].append(measure(graphs[name], args.calls))
    medians = {name: statistics.median(values) for name, values in samples.items()}
    return dict(
        benchmark="gptq_weight_only_gemm" if args.artifact else "synthetic_weight_only_gemm",
        artifact=provenance, cuda_operator="aten::_weight_int4pack_mm",
        reference_operator="aten::mm", activation_dtype="bfloat16", weight_bits=4,
        gpu=torch.cuda.get_device_name(), compute_capability=torch.cuda.get_device_capability(),
        torch_version=str(torch.__version__), cuda_build=torch.version.cuda,
        m=args.m, n=n, k=k, group_size=group, inner_k_tiles=2,
        seed=args.seed, packed_weight_bytes=packed.nbytes, scale_zero_bytes=scale_zero.nbytes,
        dense_weight_bytes=weight.nbytes, relative_l2_error=rel_error,
        timing="CUDA events around graph replay; microseconds per GEMM, resident inputs",
        warmup_calls=args.warmup, calls_per_graph=args.calls, repeats=args.repeats,
        samples_us=samples, median_us=medians,
        dense_over_packed_speedup=medians["dense_bf16"] / medians["packed_int4"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--m", type=int, default=1, help="activation rows")
    p.add_argument("--n", type=int, default=192, help="output features, multiple of 8")
    p.add_argument("--k", type=int, default=192, help="input features, divisible by group size")
    p.add_argument("--group-size", type=int, choices=(32, 64, 128, 256), default=64)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--calls", type=int, default=100, help="GEMMs per graph replay")
    p.add_argument("--repeats", type=int, default=11, help="timed replays per implementation")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--artifact", type=Path, help="GPTQ artifact directory. N, K and group size come from the layer.")
    p.add_argument("--layer", default="time_embedding.project.2.weight", help="artifact weight name")
    p.add_argument("--out", type=Path, help="also save JSON to a new file")
    args = p.parse_args()
    if min(args.m, args.n, args.k, args.warmup, args.calls, args.repeats) < 1:
        p.error("dimensions and timing counts must be positive")
    if args.n % 8 or args.k % args.group_size:
        p.error("N must be a multiple of 8 and K must be divisible by group size")
    if args.out and args.out.exists():
        p.error(f"output already exists: {args.out}")
    try:
        result = benchmark(args)
    except RuntimeError as exc:
        p.exit(1, f"Benchmark failed: {exc}\n")
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as out:
            out.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
