"""Profile all brain W4 convolutions and replay the slowest difference on real patches."""
import argparse
import csv
import hashlib
import json
import os
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from brain_packed_slice import prepare, write_json
from brain_ddpm_scratch_v1 import reconstruct as m2
from brain_ddpm_scratch_v1.config import load_config, volume_path
from brain_ddpm_scratch_v1.data import checked_path
from brain_ddpm_scratch_v1.train import digest
from unet_gptq.diffusion.brain_coarse_refine import coarse_refine
from unet_gptq.train.brain_fp import DEFAULT_PROTOCOL, file_noise, load_source

MODES = ("dense_bf16", "packed_int4")
CALLS = 120


def events(count):
    markers = [torch.cuda.Event(enable_timing=True) for _ in range(count)]
    for marker in markers:
        marker.record()  # Allocate CUDA event handles before measuring.
    return markers


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def profile_route(sample, mode, convs):
    times = {name: events(2 * CALLS) for name in convs}
    counters = dict.fromkeys(convs, 0)

    def begin(name, module, inputs):
        times[name][2 * counters[name]].record()

    def end(name, module, inputs, output):
        times[name][2 * counters[name] + 1].record()
        counters[name] += 1

    with ExitStack() as stack:
        for name, layer in convs.items():
            stack.callback(layer.register_forward_pre_hook(partial(begin, name)).remove)
            stack.callback(layer.register_forward_hook(partial(end, name)).remove)
        sample(mode)
    if set(counters.values()) != {CALLS}:
        raise RuntimeError("Incomplete convolution profile")
    return {name: [a.elapsed_time(b) for a, b in zip(t[::2], t[1::2])] for name, t in times.items()}


def detail(sample, layer, timesteps, paired=False, reverse_order=False):
    # In the ordinary packed pass distinguish input lowering, actual GEMM, and output copy/bias.
    # In paired passes pass ONE contiguous matrix (including padding) to both GEMMs.
    width = 3 if paired else 5
    marks = [events(width) for _ in range(CALLS)]
    t_weight = F.pad(layer.weight.flatten(1), (0, layer.padded_k - layer.k, 0, layer.padded_n - layer.n)).T
    counter = 0
    records = []
    errors = []

    def instrumented(x):
        nonlocal counter
        mark = marks[counter]
        row = dict(call=counter+1, stage="coarse" if counter < 100 else "refine", timestep=timesteps[counter])
        if not paired:
            mark[0].record()
        patches, shape = layer.patch_rows(x)
        if paired:
            dense_first = (counter % 2 == 0) != reverse_order
            row["first"] = "dense_bf16" if dense_first else "packed_int4"
            mark[0].record()
            if dense_first:
                dense = torch.mm(patches, t_weight)
                mark[1].record()
                packed = layer.packed_mm(patches)
            else:
                packed = layer.packed_mm(patches)
                mark[1].record()
                dense = torch.mm(patches, t_weight)
            mark[2].record()
            if counter in (0, 99, 100, 119):
                ref = dense[:, :layer.n].float()
                err = (packed[:, :layer.n].float() - ref).norm() / ref.norm().clamp_min(1e-12)
                errors.append((counter+1, err))
            out = layer.output_layout(packed, shape)
        else:
            mark[1].record()
            packed = layer.packed_mm(patches)
            mark[2].record()
            out = layer.output_layout(packed, shape)
            mark[3].record()
        row["matrix_shape"] = list(patches.shape)
        records.append(row)
        counter += 1
        return out

    def after_bias(module, inputs, output):
        marks[counter-1][4].record()

    layer.packed_product = instrumented
    try:
        with ExitStack() as stack:
            if not paired:
                stack.callback(layer.register_forward_hook(after_bias).remove)
            sample("packed_int4")
    finally:
        del layer.packed_product
    if counter != CALLS:
        raise RuntimeError("Incomplete target profile")
    for mark, row in zip(marks, records):
        durations = [a.elapsed_time(b) for a,b in zip(mark,mark[1:])]
        if paired:
            dense, packed = durations if row["first"] == "dense_bf16" else durations[::-1]
            row.update(dense_mm_ms=dense, packed_mm_ms=packed)
        else:
            row.update(zip(("patch_rows_ms","packed_mm_ms","output_layout_ms","bias_and_return_ms"),durations))
    return records, {i:float(e) for i,e in errors}


@torch.inference_mode()
def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cfg = load_config(args.config)
    protocol = yaml.safe_load(DEFAULT_PROTOCOL.read_text())
    ps = cfg["paths"]
    evaluation_records = protocol["evaluation_records"]
    if not evaluation_records:
        raise ValueError("Set evaluation_records in the local protocol to the validation rows to profile")
    ri = evaluation_records[0] if args.record is None else args.record
    idx = protocol["slice_index"]
    if ri not in evaluation_records:
        raise ValueError("Expected an existing evaluation case")
    out = volume_path(cfg, args.out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    root = volume_path(cfg, args.artifacts)
    _, selection, net, alpha = load_source(cfg, protocol, args.weight_kind, "cuda")
    layers, manifest, _, _ = prepare(net, root / args.weight_kind, selection)
    convs = {name:layer for name,layer in layers.items() if layer.is_conv}
    v = [v for v in json.loads(ps["manifest"].read_text())["volumes"] if v["split"]=="val"][ri]
    base = volume_path(cfg, args.baseline)
    with np.load(base/f"val{ri}-s{idx}.npz") as z:
        mask = m2.binary_mask(z["mask"], v["kspace_shape"][-2:])
        prior = json.loads(z["metadata"].item())
    noise_path, arr = file_noise(out, base, protocol["seed"], protocol["coarse_samples"], mask.shape)
    if (ri,idx,v["sha256"],digest(ps["manifest"]),hashlib.sha256(mask).hexdigest(),digest(noise_path)) != (
            prior["record_index"],prior["slice_index"],prior["source_sha256"],prior["manifest_sha256"],
            prior["mask_sha256"],prior["noise_sha256"]):
        raise ValueError("Mismatch with original FP case")
    reference_dir = volume_path(cfg,args.slice_reference) / args.weight_kind
    with np.load(reference_dir/f"val{ri}-s{idx}.npz") as z:
        expected = {mode:z[mode] for mode in MODES}
    y = m2.read_observation(checked_path(ps["data_root"],v),idx,mask).cuda()
    mask_gpu = torch.from_numpy(mask).cuda()
    noise = torch.from_numpy(arr).cuda()
    timesteps = [c["t"] for c in prior["trace"]]

    def denoise(x,t):
        return net(x.bfloat16(),t).float()

    def sample(mode):
        for layer in layers.values():
            layer.use_packed = mode == "packed_int4"
        torch.cuda.synchronize()
        r = coarse_refine(denoise,y,mask_gpu,acs_width=cfg["data"]["acs_width"], samples=protocol["coarse_samples"],
                          alpha_bar=alpha, sense_step=protocol["sense_step"], noise=noise, diagnostics=False)
        torch.cuda.synchronize()
        if [c["t"] for c in r.trace] != timesteps or not np.array_equal(r.image.cpu().numpy(), expected[mode]):
            raise RuntimeError(f"Profiled {mode} output differs from saved reconstruction")

    if args.patch_gemm:
        from real_patch_gemm import fixed_patch_benchmark
        name = "up_projections.2.weight"
        fixed_patch_benchmark(sample, convs[name], name, root / args.weight_kind / "quantization.pt",
                              dict(record=ri, slice_index=idx, source=v["path"], weight_kind=args.weight_kind,
                                   w4_sha256=manifest["w4_checkpoint_sha256"], grid_sha256=manifest["quantization_parameters_sha256"],
                                   noise_sha256=prior["noise_sha256"], mask_sha256=prior["mask_sha256"], timestep=timesteps[100]),
                              out, root / f"conv-profile-val{ri}-s{idx}" / "summary.json")
        return
    if args.kernel_list:
        from conv_kernel_audit import audit
        audit(sample, convs, out, dict(record=ri, slice_index=idx, weight_kind=args.weight_kind,
                                       w4_sha256=manifest["w4_checkpoint_sha256"], source=v["path"],
                                       mask_sha256=prior["mask_sha256"], noise_sha256=prior["noise_sha256"],
                                       timesteps=[timesteps[0], timesteps[100]], deterministic=True,
                                       cudnn_benchmark=False, allow_tf32=False))
        return

    for mode in MODES:
        sample(mode)
    profiles = {mode:[] for mode in MODES}
    for repeat in range(args.repeats):
        for mode in (MODES if repeat%2 == 0 else MODES[::-1]):
            profiles[mode].append(profile_route(sample, mode, convs))
        print(f"All {len(convs)} convolutions profiled, pair {repeat+1}/{args.repeats}",flush=True)
    ranks = []
    for name in convs:
        totals = {mode:[sum(d[name]) for d in profiles[mode]] for mode in MODES}
        dense,packed = [median(totals[mode]) for mode in MODES]
        ranks.append(dict(layer=name, dense_total_ms=dense, packed_total_ms=packed,
                          delta_ms=packed-dense, paired_deltas_ms=[b-a for a,b in zip(*totals.values())]))
    ranks.sort(key=lambda row:row["delta_ms"], reverse=True)
    write_csv(out/"layer-ranking.csv",ranks)
    write_json(out/"layer-event-ms.json",profiles)
    winner = ranks[0]["layer"]
    print(f"Top convolution: {winner}, delta {ranks[0]['delta_ms']:.1f} ms",flush=True)
    stage_rows,_ = detail(sample,convs[winner],timesteps)
    write_csv(out/"target-breakdown.csv", stage_rows)
    paired_rows,errors = [],[]
    for rev in (False,True):
        rows,err = detail(sample,convs[winner],timesteps,paired=True,reverse_order=rev)
        paired_rows.extend(dict(replay=int(rev)+1, **r) for r in rows)
        errors.append(err)
    write_csv(out/"same-patch-gemm.csv",paired_rows)
    write_json(out/"summary.json",dict(record=ri,slice_index=idx,source=v["path"],weight_kind=args.weight_kind,
               w4_sha256=manifest["w4_checkpoint_sha256"],noise_sha256=prior["noise_sha256"],
               mask_sha256=prior["mask_sha256"], GPU=torch.cuda.get_device_name(),torch=str(torch.__version__),
               method="preallocated current-stream CUDA events; median of summed 120 layer intervals per route",
               profile_repeats=args.repeats,layer_count=len(convs),winner=ranks[0],runner_up=ranks[1],
               matrix_shape=stage_rows[0]["matrix_shape"],output_columns=convs[winner].padded_n,
               logical_k=convs[winner].k,logical_n=convs[winner].n,
               stage_totals_ms={k:sum(r[k] for r in stage_rows) for k in stage_rows[0] if k.endswith("_ms")},
               paired_gemm_totals_ms={k:sum(r[k] for r in paired_rows)/2 for k in ("dense_mm_ms","packed_mm_ms")},
               gemm_relative_l2_by_call=errors,matched_previous_reconstructions=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--record", type=int, help="Validation row to profile (default: first evaluation_records entry)")
    p.add_argument("--weight-kind",choices=("model","ema"),default="model")
    p.add_argument("--artifacts",default="brain-data/local-100k/w4-g64")
    p.add_argument("--baseline",default="brain-data/local-100k/recon/coarse-refine-fp-seed1")
    p.add_argument("--slice-reference",default="brain-data/local-100k/w4-g64/slice-packed-bf16")
    p.add_argument("--out",required=True)
    p.add_argument("--repeats",type=int,default=3)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--kernel-list", action="store_true", help="Capture and replay device kernels for every Conv2d")
    mode.add_argument("--patch-gemm", action="store_true", help="Microbenchmark up_projections.2 on one fixed real patch matrix")
    args=p.parse_args()
    if args.repeats<1:
        p.error("--repeats must be positive")
    run(args)
