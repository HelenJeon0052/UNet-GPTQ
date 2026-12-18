"""Shared validation and paired metric handling for M4 activation policies."""
import csv
import hashlib
import json
import math
from pathlib import Path

import yaml

from unet_gptq.evaluation.roi_eval import require as check, summarize, write_csv as table

ROI_METRICS = ("roi_nmse", "roi_ssim", "contrast", "contrast_err", "gradient_nmse",
               "hf_nmse", "hf_energy_ratio", "hf_ratio_err")
SLICE_METRICS = ("magnitude_nmse", "magnitude_ssim")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def inputs(parser):
    for name in ("manifest", "protocol", "cases", "out"):
        parser.add_argument("--" + name, type=Path, required=True)


def source(args, plan):
    """Index M3 targets.json or an roi_eval case list by source hash, slice and ROI."""
    manifest = load(args.manifest)
    protocol = yaml.safe_load(args.protocol.read_text())
    check(sha(args.manifest) == plan["manifest_sha256"] and protocol == plan["protocol"],
          "different M0 or protocol")
    volumes = [v for v in manifest["volumes"] if v["split"] == "val"]
    by_hash = {v["sha256"]: v for v in volumes}
    check(len(by_hash) == len(volumes), "ambiguous validation source")
    setup = volumes[protocol["setup_record"]]["group_id"]
    cases = load(args.cases)
    if isinstance(cases, dict):
        check(cases["manifest"] == plan["manifest_sha256"] and cases["protocol"] == protocol
              and cases["split"] == "val" and cases["hashes"]["w4"] == plan["w4_sha256"],
              "incompatible M3 targets")
        cases = cases["cases"]
    target = {}
    for case in cases:
        exam = case["source_sha256"]
        index = case.get("slice_index", case.get("slice"))
        check(exam in by_hash, "case outside validation")
        volume = by_hash[exam]
        group = volume["group_id"]
        check(group != setup and group == case.get("group", group)
              and type(index) is int and 0 <= index < volume["kspace_shape"][0],
              "unexpected exam group or slice")
        key = (exam, index)
        check(key not in target, "duplicate target slice")
        target[key] = dict(group=group, rois=case["rois"], mask=case.get("mask_sha256"))
    check(target, "empty target manifest")
    return target


def values(row, prefix, metrics):
    result = {}
    for metric in metrics:
        raw = row[f"{prefix}_{metric}"]
        value = float(raw) if raw != "" else None
        check(value is None or math.isfinite(value), f"nonfinite {prefix} {metric}")
        result[metric] = value
    return result


def scores(folder, target, plan, policy):
    """Use B0 and ZF from each arm's roi_eval --comparison activation output."""
    expected = [i for i, b in enumerate(plan["activation_bits_by_call"][policy]) if b == 8]
    slices, boxes = {}, {}
    expected_boxes = {(*k, i): roi for k, case in target.items() for i, roi in enumerate(case["rois"])}
    for level, filename, metrics, dest in (("slice", "slice_metrics.csv", SLICE_METRICS, slices),
                                           ("roi", "paired.csv", ROI_METRICS, boxes)):
        if level == "roi" and not expected_boxes and not (folder / filename).exists():
            continue
        for row in read_csv(folder / filename):
            key = row["exam"], int(row["slice"])
            check(key in target and row["split"] == "val" and row["weight_kind"] == "model",
                  "unexpected validation case")
            check(row["execution_path"].strip(), "missing execution path")
            if level == "slice":
                check(row["seed"] == str(plan["protocol"]["seed"]), "unexpected reconstruction seed")
                check(json.loads(row["a8_call_indices"]) == expected, "unexpected A8 mask")
                for field in ("w4_sha256", "activation_calibration_sha256"):
                    check(row[field] == plan[field], field + " mismatch")
                check(not target[key]["mask"] or row["mask_sha256"] == target[key]["mask"],
                      "target mask mismatch")
                extra = {name: row[name] for name in ("noise_sha256", "mask_sha256")}
            else:
                check(key in slices and row["execution_path"] == slices[key]["execution_path"],
                      "ROI execution path mismatch")
                key = (*key, int(row["roi"]))
                check(key in expected_boxes, "unexpected ROI")
                roi = expected_boxes[key]
                check(row["kind"] == roi["kind"] and row["label"] == roi.get("label", "")
                      and int(row["pixels"]) == roi.get("pixels", int(row["pixels"]))
                      and row["clipped"] in ("True", "False"), "ROI identity mismatch")
                extra = {name: row[name] for name in ("kind", "label", "pixels", "size", "clipped",
                                                       "background_pixels")}
            check(key not in dest, f"duplicate {level}")
            dest[key] = dict(extra, exam=target[key[:2]]["group"], source_sha256=key[0], slice=key[1],
                             roi=key[2] if level == "roi" else "", level=level,
                             execution_path=row["execution_path"], ssim_data_range=row["ssim_data_range"],
                             ssim_valid_pixels=row["ssim_valid_pixels"],
                             left=values(row, "a4", metrics), right=values(row, "selective_a8", metrics),
                             zf=values(row, "zf", metrics))
    check(slices.keys() == target.keys() and boxes.keys() == expected_boxes.keys(),
          "unexpected or missing scored slices or ROIs")
    check(len({x["execution_path"] for x in slices.values()}) == 1, "mixed execution paths")
    return {**slices, **boxes}


def contrast(baseline, candidate, name):
    """Form per-case paired differences before averaging within each exam."""
    rows = []
    for key, right in candidate.items():
        left = baseline[key]
        row = {k: v for k, v in right.items() if k not in ("left", "right", "zf")}
        row["comparison"] = name
        for metric, value in right["right"].items():
            before = left[metric]
            row["baseline_" + metric] = before
            row["b1_" + metric] = value
            row["zf_" + metric] = right["zf"][metric]
            row["delta_" + metric] = value - before if value is not None and before is not None else None
        rows.append(row)
    return rows


def save(out, rows, files):
    out.mkdir(parents=True, exist_ok=False)
    summary = []
    for level in ("slice", "roi"):
        group = [r for r in rows if r["level"] == level]
        if not group:
            continue
        table(out / f"{level}_comparisons.csv", group)
        valid = [r for r in group if r.get("clipped") != "True"]
        summary.extend(summarize(valid, ("comparison", "level"), "n_" + level + "s"))
    write_json(out / "summary.json", summary)
    write_json(out / "inputs.json", {str(f): sha(f) for f in files})
