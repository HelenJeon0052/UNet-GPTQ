"""Evaluate paired MRI reconstructions on full slices and annotated ROIs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, uniform_filter

SSIM_WINDOW = 7
SSIM_BORDER = SSIM_WINDOW // 2
SSIM_UNCOMPUTED = object()
COMPARISONS = {
    "fp-w4": ("fp", "w4"),
    "activation": ("a4", "selective_a8"),
}
PAIR_KEYS = """
    record_index slice_index split role source_sha256 manifest_sha256 source_fp_sha256
    step weight_kind seed sampler mask_sha256 noise_sha256 calls acs_scale sense_step
    coarse_samples fft acs_width training_timesteps dc reverse_variance refine_input clip_x0
""".split()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def crop_origin(shape, crop):
    h, w = shape
    ch, cw = crop
    require(0 < ch <= h and 0 < cw <= w, "invalid crop")
    return (h - ch) // 2, (w - cw) // 2


def box_mask(box, shape, crop, flip):
    top, left = crop_origin(shape, crop)
    ch, cw = crop
    x, y, bw, bh = map(float, box)
    require(np.isfinite([x, y, bw, bh]).all() and bw > 0 and bh > 0, "invalid box")
    if flip:
        y = shape[0] - (y + bh)
    x0, y0 = round(x - left), round(y - top)
    x1, y1 = round(x + bw - left), round(y + bh - top)
    mask = np.zeros(crop, dtype=bool)
    if x1 > 0 and y1 > 0:
        mask[max(0, y0):min(ch, y1), max(0, x0):min(cw, x1)] = True
    clipped = int(mask.sum()) != (x1 - x0) * (y1 - y0)
    return mask, clipped


def crop_array(a, shape):
    top, left = crop_origin(a.shape, shape)
    ch, cw = shape
    return a[top:top + ch, left:left + cw]


def ratio(a, b):
    return float(a / b) if b > 1e-12 else None


def valid_centers(mask):
    return mask[SSIM_BORDER:-SSIM_BORDER, SSIM_BORDER:-SSIM_BORDER]


def ssim_maps(ref, images):
    """Keep only centers with a complete 7x7 window inside the image."""
    ref = np.asarray(ref, dtype=float)
    data_range = float(np.ptp(ref))
    if data_range <= 0 or min(ref.shape) < SSIM_WINDOW:
        return data_range, dict.fromkeys(images)

    pixels = SSIM_WINDOW**2
    cov_norm = pixels / (pixels - 1)
    c1 = (0.01 * data_range)**2
    c2 = (0.03 * data_range)**2
    ref_mean = uniform_filter(ref, size=SSIM_WINDOW)
    ref_var = cov_norm * (uniform_filter(ref**2, size=SSIM_WINDOW) - ref_mean**2)
    maps = {}
    for label, image in images.items():
        image = np.asarray(image, dtype=float)
        require(image.shape == ref.shape, "SSIM image shape mismatch")
        mean = uniform_filter(image, size=SSIM_WINDOW)
        var = cov_norm * (uniform_filter(image**2, size=SSIM_WINDOW) - mean**2)
        cov = cov_norm * (uniform_filter(ref * image, size=SSIM_WINDOW) - ref_mean * mean)
        numerator = (2 * ref_mean * mean + c1) * (2 * cov + c2)
        denom = (ref_mean**2 + mean**2 + c1) * (ref_var + var + c2)
        maps[label] = valid_centers(numerator / denom)
    return data_range, maps


def mean_ssim(score_map, center=None):
    if score_map is None:
        return None
    scores = score_map if center is None else score_map[center]
    return float(scores.mean()) if scores.size else None


def roi_ssim(x, r, m):
    _, maps = ssim_maps(r, {"image": x})
    return mean_ssim(maps["image"], valid_centers(m))


def metrics(x, r, m, bg, *, score_map=SSIM_UNCOMPUTED):
    def contrast(image):
        if not bg.any() or not m.any():
            return None
        background = image[bg].mean()
        return ratio(image[m].mean() - background, abs(background))

    x = np.asarray(x, dtype=float)
    r = np.asarray(r, dtype=float)
    hx = x - gaussian_filter(x, 1.0)
    hr = r - gaussian_filter(r, 1.0)
    cx, cr = contrast(x), contrast(r)
    gradient_error = 0.0
    gradient_energy = 0.0
    # Include each edge with at least one endpoint in the ROI.
    for axis, valid in enumerate((m[:-1] | m[1:], m[:, :-1] | m[:, 1:])):
        dx = np.diff(x, axis=axis)[valid]
        dr = np.diff(r, axis=axis)[valid]
        gradient_error += np.sum((dx - dr)**2)
        gradient_energy += np.sum(dr**2)
    if score_map is SSIM_UNCOMPUTED:
        ssim = roi_ssim(x, r, m)
    else:
        ssim = mean_ssim(score_map, valid_centers(m))
    hf_energy = np.sum(hr[m]**2)
    energy_ratio = ratio(np.sum(hx[m]**2), hf_energy)
    return dict(
        roi_ssim=ssim,
        roi_nmse=ratio(np.sum((x[m] - r[m])**2), np.sum(r[m]**2)),
        contrast=cx,
        contrast_err=abs(cx - cr) if cx is not None and cr is not None else None,
        hf_energy_ratio=energy_ratio,
        hf_ratio_err=abs(energy_ratio - 1) if energy_ratio is not None else None,
        hf_nmse=ratio(np.sum((hx[m] - hr[m])**2), hf_energy),
        gradient_nmse=ratio(gradient_error, gradient_energy),
    )


def load_npz(spec, *, raw_zf=False):
    if isinstance(spec, (str, Path)):
        spec = {"npz": spec}
    with np.load(spec["npz"], allow_pickle=False) as bundle:
        metadata = json.loads(bundle["metadata"].item()) if "metadata" in bundle else {}
        require(isinstance(metadata, dict), "expected NPZ metadata object")
        if "metadata" in spec:
            sidecar = json.loads(Path(spec["metadata"]).read_text())
            require(isinstance(sidecar, dict), "expected metadata sidecar object")
            for key in metadata.keys() & sidecar.keys():
                require(metadata[key] == sidecar[key], f"sidecar conflicts with NPZ: {key}")
            metadata.update(sidecar)
        image = np.abs(bundle[spec.get("image_key", "refined")]).astype(float)
        zero_filled = bundle["zero_filled"]
        if not raw_zf:
            zero_filled = np.abs(zero_filled).astype(float)
        return image, bundle["mask"], metadata, zero_filled


def trace_order(metadata):
    trace = metadata.get("trace")
    require(isinstance(trace, list) and trace, "missing denoiser trace")
    order = []
    for entry in trace:
        require(isinstance(entry, dict) and entry.get("stage") in ("coarse", "refine")
                and type(entry.get("t")) is int, "invalid denoiser trace")
        order.append((entry["stage"], entry["t"], entry.get("sample"), entry.get("draw")))
    calls = metadata["calls"]
    if isinstance(calls, dict):
        counts = {stage: sum(row[0] == stage for row in order) for stage in ("coarse", "refine")}
        require(calls == counts, "trace stage counts disagree with calls")
    else:
        require(len(order) == calls, "trace length disagrees with calls")
    return order


def pair(a, b, comparison="fp-w4"):
    require(comparison in COMPARISONS, f"unknown comparison: {comparison}")
    left, right = COMPARISONS[comparison]
    if comparison == "fp-w4":
        # Legacy FP archives predate both precision and source_fp_sha256.
        if "source_fp_sha256" not in a and "precision" not in a:
            a = dict(a, precision="fp32", source_fp_sha256=a.get("checkpoint_sha256"))
        require(a.get("precision") == "fp32" and b.get("precision") == "gptq_w4",
                "precision mismatch")
    for key in PAIR_KEYS:
        require(a.get(key) is not None, f"missing {left} metadata: {key}")
        require(b.get(key) is not None, f"missing {right} metadata: {key}")
        require(a[key] == b[key], f"pair mismatch: {key}")
    require(a["sampler"] == "coarse_refine" and a["step"] == 100000, "unexpected protocol")
    require(trace_order(a) == trace_order(b), "trace mismatch")
    if comparison == "activation":
        pair_activation(a, b)
    else:
        require(a.get("checkpoint_sha256") == a["source_fp_sha256"], "FP provenance mismatch")


def pair_activation(a4, selective_a8):
    require(a4.get("precision") == selective_a8.get("precision") == "gptq_w4",
            "activation pair requires W4")
    for key in ("checkpoint_sha256", "activation_calibration_sha256", "execution_path"):
        value = a4.get(key)
        require(isinstance(value, str) and value.strip() and value == selective_a8.get(key),
                f"activation pair mismatch: {key}")
        if key.endswith("_sha256"):
            require(len(value) == 64 and all(c in "0123456789abcdefABCDEF" for c in value),
                    f"invalid activation provenance: {key}")
    for metadata, expected_a8 in ((a4, 0), (selective_a8, 12)):
        require(metadata.get("calls") in (120, {"coarse": 100, "refine": 20})
                and len(metadata.get("trace", [])) == 120, "activation pair requires 120 denoiser calls")
        bits = metadata.get("activation_bits_by_call")
        require(isinstance(bits, list) and len(bits) == 120
                and all(type(bit) is int and bit in (4, 8) for bit in bits)
                and bits.count(8) == expected_a8,
                f"expected {expected_a8}/120 A8 calls in activation_bits_by_call")


def add_scores(row, scores, baseline, candidate):
    for metric in scores[baseline]:
        for label, values in scores.items():
            row[f"{label}_{metric}"] = values[metric]
        before, after = scores[baseline][metric], scores[candidate][metric]
        row[f"delta_{metric}"] = after - before if before is not None and after is not None else None


def roi_masks(case, shape, image_shape):
    masks = []
    for index, roi in enumerate(case["rois"]):
        kind = roi["kind"]
        require(kind in {"bbox", "segmentation"}, "unknown ROI kind")
        if kind == "bbox":
            mask, clipped = box_mask(roi["xywh"], shape, image_shape, case["flip_y"])
        else:
            segmentation = np.load(roi["mask"], allow_pickle=False)
            require(segmentation.shape == shape and np.isin(segmentation, [0, 1]).all(), "invalid segmentation")
            segmentation = segmentation.astype(bool)
            if case["flip_y"]:
                segmentation = segmentation[::-1]
            mask = crop_array(segmentation, image_shape)
            clipped = bool(mask.sum() != segmentation.sum())
        masks.append((index, roi, mask, clipped))
    return masks


def summarize(rows, group_fields, count_field):
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in group_fields)
        groups.setdefault(key, []).append(row)
    summary = []
    rng = np.random.default_rng(1)
    for key, group in groups.items():
        for metric in (name for name in group[0] if name.startswith("delta_")):
            exams = {}
            for row in group:
                if row[metric] is not None:
                    exams.setdefault(row["exam"], []).append(row[metric])
            values = np.array([np.mean(scores) for scores in exams.values()])
            n_ex = len(values)
            n_defined = sum(map(len, exams.values()))
            ci = None
            if n_ex >= 2:
                means = rng.choice(values, (2000, n_ex), replace=True).mean(1)
                ci = np.quantile(means, [0.025, 0.975]).tolist()
            summary.append({
                "group": key, "metric": metric, "n_exams": n_ex, count_field: len(group),
                "n_defined": n_defined, "n_undefined": len(group) - n_defined,
                "mean": float(values.mean()) if n_ex else None, "ci95": ci,
            })

    return summary


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    comparison = getattr(args, "comparison", "fp-w4")
    require(comparison in COMPARISONS, f"unknown comparison: {comparison}")
    baseline, candidate = COMPARISONS[comparison]
    manifest = json.loads(args.cases.read_text())
    require(isinstance(manifest, list), "expected a list of cases")
    rows, slice_rows, audit = [], [], []
    seen, exam_splits = set(), {}
    for case in manifest:
        first, first_mask, a, zf = load_npz(case[baseline], raw_zf=True)
        second, second_mask, b, second_zf = load_npz(case[candidate], raw_zf=True)
        pair(a, b, comparison)
        if a["role"] != "evaluation":
            continue
        identity = dict(exam=a["source_sha256"], slice=a["slice_index"],
                        split=a["split"], weight_kind=a["weight_kind"])
        key = (identity["exam"], identity["slice"], identity["weight_kind"])
        if comparison == "activation":
            identity["execution_path"] = a["execution_path"]
            key = (*key, identity["execution_path"])
        require(key not in seen, "duplicate case")
        seen.add(key)
        split = exam_splits.setdefault(identity["exam"], identity["split"])
        require(split == identity["split"], "exam appears in multiple data splits")
        require(case["source_sha256"] == a["source_sha256"] and case["slice_index"] == a["slice_index"],
                "case source or slice mismatch")
        require(np.array_equal(first_mask, second_mask), "mask mismatch")
        for mask in (first_mask, second_mask):
            require(hashlib.sha256(mask.tobytes()).hexdigest() == a["mask_sha256"], "mask hash mismatch")
        require(np.array_equal(zf, second_zf), "zero-filled mismatch")
        zf = np.abs(zf).astype(float)
        reference = np.load(case["reference"], allow_pickle=False)
        require(np.isrealobj(reference) and reference.ndim == 2 and first.ndim == 2
                and first.shape == second.shape == zf.shape,
                "expected 2D magnitude reference and matching images")
        reference = reference.astype(float)
        require(all(np.isfinite(v).all() for v in (reference, first, second, zf))
                and (reference >= 0).all(), "invalid image")
        shape = tuple(case["annotation_shape"])
        require(reference.shape == shape, "reference and annotation grid mismatch")
        require(type(case["flip_y"]) is bool, "explicit flip required")
        reference = crop_array(reference, first.shape)
        images = {baseline: first, candidate: second, "zf": zf, "ref": reference}
        data_range, maps = ssim_maps(reference, images)
        slice_row = dict(
            identity, seed=a["seed"], mask_sha256=a["mask_sha256"], noise_sha256=a["noise_sha256"],
            ssim_data_range=data_range, ssim_valid_pixels=maps["ref"].size if maps["ref"] is not None else 0,
        )
        if comparison == "activation":
            indices = [i for i, bit in enumerate(b["activation_bits_by_call"]) if bit == 8]
            slice_row.update(
                w4_sha256=a["checkpoint_sha256"],
                activation_calibration_sha256=a["activation_calibration_sha256"],
                a8_call_indices=json.dumps(indices),
            )
        energy = float(np.sum(reference**2))
        slice_scores = {
            label: dict(
                magnitude_ssim=mean_ssim(maps[label]),
                magnitude_nmse=float(np.sum((image - reference)**2) / energy) if energy > 0 else None,
            )
            for label, image in images.items()
        }
        add_scores(slice_row, slice_scores, baseline, candidate)
        slice_rows.append(slice_row)

        masks = roi_masks(case, shape, first.shape)
        union = np.zeros(first.shape, dtype=bool)
        for _, _, mask, _ in masks:
            union |= mask
        for index, roi, mask, clipped in masks:
            n_pixels = int(mask.sum())
            valid_pixels = int(valid_centers(mask).sum()) if maps["ref"] is not None else 0
            audit.append(dict(case=str(key), roi=index, kind=roi["kind"], pixels=n_pixels,
                              clipped=clipped, ssim_valid_pixels=valid_pixels, ssim_data_range=data_range))
            if not n_pixels:
                continue
            bg = binary_dilation(mask, iterations=5) & ~binary_dilation(mask, iterations=1) & ~union
            bg &= reference > 0.05 * reference.max()
            size = "small" if n_pixels < 64 else "medium" if n_pixels < 256 else "large"
            row = dict(
                identity, roi=index, kind=roi["kind"], label=roi.get("label", ""), pixels=n_pixels,
                size=size, clipped=clipped, background_pixels=int(bg.sum()),
                ssim_valid_pixels=valid_pixels, ssim_data_range=data_range,
            )
            scores = {
                label: metrics(image, reference, mask, bg, score_map=maps[label])
                for label, image in images.items()
            }
            add_scores(row, scores, baseline, candidate)
            rows.append(row)

    require(slice_rows, "no matching evaluation slices")
    groups = ("split", "weight_kind")
    if comparison == "activation":
        groups = (*groups, "execution_path")
    summaries = {
        "slice_summary.json": summarize(slice_rows, groups, "n_slices"),
        "summary.json": summarize([row for row in rows if not row["clipped"]],
                                  (*groups, "kind", "size"), "n_rois"),
        "audit.json": audit,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "slice_metrics.csv", slice_rows)
    if rows:
        write_csv(args.out / "paired.csv", rows)
    for name, summary in summaries.items():
        (args.out / name).write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score paired MRI reconstructions and lesion ROIs")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--comparison", choices=COMPARISONS, default="fp-w4")
    run(parser.parse_args())
