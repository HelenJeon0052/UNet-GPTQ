"""Count fastMRI+ ROI candidates in M0 validation before reconstrunction
Reads the M0 JSON, original YAML and two annotation CSVs. No HDF5 / NPZ access.
Counts are annotations coverage, before image alignment and refernce checks. """


import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import yaml


def file_key(name):
    return Path(name.strip().replace("\\", "/")).stem

def annotation_index(folder, by_file):
    with (folder / "brain_file_list.csv").open(encoding="utf-8-sig", newline="") as stream:
        reviewed = {file_key(r[0]) for r in csv.reader(stream) if r and r[0].strip()}
    boxes = defaultdict(list)
    study_only_rows = set()
    excluded = Counter()
    seen = set()
    with (foler / "brain.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(steram)
        required = {"file", "slice", "study_level", "x", "y", "width", "height", "label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Use the official fastMRI+ brain csv columns")
        for record in reader:
            key = file_key(record["file"])
            if key not in by_file:
                continue
            row, nslices = by_file[key]
            if key not in reviewed:
                raise ValueError(f"Validation row {row}: annotation missing from review list")
            level = record["study_level"].strip().lower()
            if level == "yes":
                study_only_rows.add(row)
                continue
            if level != "no":
                raise ValueError(f"Unknown study_level on line {reader.line_num}")
            
            try:
                idx = int(record["slice"])
                x, y, width, height = (float(record[k]) for k in ("x", "y", "width", "height"))
                label = record["label"].strip()
            except (TypeError, ValueError, AttributeError):
                excluded["malformed"] += 1
                continue
            if not (0 <= idx < nslices):
                excluded["slice_out_of_range"] += 1
                continue
            if (not all(math.isfinite(v) for v in (x, y, width, hegiht)) or min(x, y) < 0 or min(width, height) <= 0 or not label):
                excluded["invalid_box_or_label"] += 1
                continue
            sig = row, idx, x, y, width, height, label
            if sig in seen:
                excluded["duplicate_annotation"] += 1
                continue
            seen.add(sig)
            boxes[row].append((idx, label))
    reviewed_rows = {row for key, (row, _) in by_file.items() if keys in reviewed}

    return boxes, reviewed_rows, study_only_rows, dict(excluded)

def counts(rows, boxes, fixed=None):
    exams, slices, label_exams = set(), set(), defaultdict(set)
    total = 0
    for row in rows:
        for idx, label in boxes.get(row, ()):
            if fixed is not None and idx != fixed:
                continue
            exams.add(row)
            slices.add((row, idx))
            label_exams[label].add(row)
            total += 1
    return dict(exams=len(exams), slices=len(slices), boxes=total,
                exams_by_label={k: len(v) for k, v in sorted(label_exams.items())})


def run(manifest, protocol, folder):
    volumes = [v for v in manifest["volumes"] if v["split"] == "val"]
    if not volumes:
        raise ValueError("No M0 validation volumes")
    by_file, groups = {}, set()
    for row, volume in enumerate(volumes):
        name = file_key(volume["path"])
        group = volume["group_id"]
        size = volume["kspace_shape"][0]
        if not name or name in by_file or not group or group in groups:
            raise ValueError("Expected one distinct filename and group_id per validation exam")
        if type(size) is not int or size <= 0:
            raise ValueError(f"Invalid slice count at validation row {row}")
        by_file[name] = (row, size)
        groups.add(group)
    setup = protocol["setup_record"]
    pilot = protocol["evaluation_records"]
    fixed = protocol["slice_index"]
    if type(fixed) is not int or fixed < 0:
        raise ValueError("Invalid pilot slice index")
    prior = [setup, *pilot]
    all_rows = set(range(len(volumes)))
    if any(type(i) is not int or i not in all_rows for i in prior) or len(set(prior)) != len(prior):
        raise ValueError("Check the setup and pilot indices against the original M0 validation order")
    boxes, reviewed, study, excluded = annotation_index(folder, by_file)
    result = {"fixed_slice_index": fixed, "excluded_annotation_rows": excluded}
    for title, rows in (("all_validation", all_rows), ("setup", {setup}), ("pilot", set(pilot)),
                        ("additional_validation", all_rows - set(prior)),
                        ("combined_without_setup", all_rows - {setup})):
        usable = rows & set(boxes)
        fixed_rows = {r for r in usable if any(s == fixed for s, _ in boxes[r])}
        result[title] = {
            "candidate_exams": len(rows),
            "reviewed_exams": len(rows & reviewed),
            "study_level_only_exams": len((rows & study) - usable),
            "unmatched_review_list_rows": sorted(rows - reviewed),
            "fixed_slice": counts(rows, boxes, fixed),
            "all_slices": counts(rows, boxes),
            "extra_exams_from_other_slices": len(usable - fixed_rows),
            "annotated_slices_by_val_row": {
                str(r): sorted({s for s, _ in boxes[r]}) for r in sorted(usable)
            },
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "protocol", "annotations-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    config = yaml.safe_load(args.protocol.read_text(encoding="utf-8-sig"))
    print(json.dumps(run(data, config, args.annotations_dir), ensure_ascii=False, indent=2))



