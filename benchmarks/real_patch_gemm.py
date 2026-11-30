"""Time just two GEMMs on the same GPU-resident patches from first refinement."""
import csv
import hashlib
import json
from statistics import median

import torch
import torch.nn.functional as F

from brain_packed_slice import write_json


def event_marks(count):
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(count)]
    for mark in marks:
        mark.record()
    torch.cuda.synchronize()
    return marks


def fixed_patch_benchmark(sample, layer, layer_name, sidecar, provenance, out, previous):
    # Retain the production lowering result itself. The reconstruction also consumes it.
    original = layer.patch_rows
    patch_start, patch_end = event_marks(2)
    captured = {}
    calls = 0

    def capture(x):
        nonlocal calls
        calls += 1
        if calls != 101:
            return original(x)
        patch_start.record()
        rows, shape = original(x)
        patch_end.record()
        captured.update(rows=rows, activation_shape=list(x.shape))
        return rows, shape

    layer.patch_rows = capture
    try:
        sample("packed_int4")
    finally:
        del layer.patch_rows
    rows = captured["rows"]
    if calls != 120 or rows.dtype != torch.bfloat16 or not rows.is_cuda or not rows.is_contiguous():
        raise RuntimeError("Unexpected trajectory or activation matrix")

    # Rebuild the dense operand explicitly from exactly the signed GPTQ codes used to pack the layer.
    grid = torch.load(sidecar, map_location="cpu", weights_only=True)[layer_name]
    codes = grid["codes"].flatten(1).cuda()
    groups = grid["group_index"].cuda()
    scales = grid["scales"].cuda()
    w_start, w_end = event_marks(2)
    w_start.record()
    bf16_scale = scales.bfloat16()
    logical_weight = (codes.float() * bf16_scale.float()[:, groups]).bfloat16()
    dense_weight_t = F.pad(logical_weight, (0, layer.padded_k-layer.k, 0, layer.padded_n-layer.n)).T
    w_end.record()
    w_end.synchronize()
    if not torch.equal(logical_weight, layer.weight.flatten(1)):
        raise RuntimeError("Explicit BF16 unpack differs from the reconstruction weight")

    def dense_mm():
        return torch.mm(rows, dense_weight_t)

    def packed_mm():
        return layer.packed_mm(rows)

    reference = dense_mm().float()
    actual = packed_mm().float()
    relative_l2 = float((actual-reference).norm() / reference.norm())
    if not relative_l2 < 0.02:
        raise RuntimeError(f"Unexpected GEMM output relative L2: {relative_l2}")
    del reference, actual

    ops = {"bf16_mm": dense_mm, "packed_int4_mm": packed_mm}
    warmup, repeats = 20, 60
    for _ in range(warmup):
        for op in ops.values():
            op()
    # Each interval brackets exactly one operator. Nothing reshapes or copies rows here.
    marks = iter(event_marks(4 * repeats))
    intervals = []
    for i in range(repeats):
        order = list(ops) if i % 2 == 0 else list(reversed(ops))
        for position, name in enumerate(order):
            start, end = next(marks), next(marks)
            start.record()
            ops[name]()
            end.record()
            intervals.append((i+1, position+1, name, start, end))
    torch.cuda.synchronize()
    samples = {name: [] for name in ops}
    with (out / "gemm-samples.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("pair", "position", "operator", "ms"))
        for pair, position, name, start, end in intervals:
            ms = start.elapsed_time(end)
            samples[name].append(ms)
            writer.writerow((pair, position, name, ms))
    medians = {name: median(values) for name, values in samples.items()}
    prior_info = None
    if previous.is_file():
        prior = json.loads(previous.read_text())
        if (prior["winner"]["layer"] == layer_name and all(
                prior[k] == provenance[k] for k in ("record", "slice_index", "w4_sha256", "noise_sha256", "mask_sha256"))):
            prior_info = dict(file=str(previous), calls=120, mean_ms=prior["stage_totals_ms"]["patch_rows_ms"]/120)
    write_json(out / "summary.json", dict(
        **provenance, layer=layer_name, stage="refine", trajectory_call=101, activation_dtype="bfloat16",
        activation_shape=captured["activation_shape"], matrix_shape=list(rows.shape), matrix_stride=list(rows.stride()),
        logical_k=layer.k, output_shape=[rows.shape[0],layer.n], group_size=layer.group,
        patch_sha256=hashlib.sha256(rows.view(torch.uint8).cpu().numpy()).hexdigest(),
        patch_materializations_for_benchmark=1, single_patch_prepare_ms=patch_start.elapsed_time(patch_end),
        previous_trajectory_patch_prepare=prior_info, explicit_bf16_unpack_and_pad_ms=w_start.elapsed_time(w_end),
        dense_weight="signed W4 codes times BF16-rounded group scales, rounded to BF16, zero-padded and transposed",
        dense_weight_t_shape=list(dense_weight_t.shape), packed_operator="aten::_weight_int4pack_mm",
        dense_operator="aten::mm", timing="one CUDA event interval per bare operator on the same resident rows",
        excluded=["patch preparation", "weight preparation", "bias", "output layout", "quality check"],
        warmup_calls_per_route=warmup, measured_calls_per_route=repeats, order="alternating AB/BA",
        gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__), median_ms=medians,
        packed_over_bf16=medians["packed_int4_mm"]/medians["bf16_mm"], output_relative_l2=relative_l2,
        trajectory_matched_saved_image=True))
