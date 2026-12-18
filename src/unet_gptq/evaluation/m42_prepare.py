"""Map authenticated M4-1 logs and frozen M3-3 records to the M4-2 input schema."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from unet_gptq.evaluation import m4_plan, m4_sensitivity, m42, roi_eval
from unet_gptq.evaluation.paired import check, load, read_csv, sha, source, table, write_json


def profile(args):
    p, _, errors, _, pixels = m4_sensitivity.read_inputs(args.selection.parent, args.previous_policy)
    check(p == load(args.selection) and p["experiment"] == "M4-1" and
          p["score"] == "mean_calib(sum((eps_A4-eps_ref)^2) - sum((eps_A8-eps_ref)^2))",
          "unexpected experiment or metric")
    train = [v for v in load(args.manifest)["volumes"] if v["split"] == "train"]
    calibration = load(args.calibration)
    artifact = load(args.weights.parent / "manifest.json")
    check(sha(args.weights.parent / "manifest.json") == p["w4_manifest_sha256"]
          and artifact["w4_checkpoint_sha256"] == sha(args.weights) == p["w4_sha256"]
          and artifact["fp_checkpoint_sha256"] == sha(args.fp) == p["protocol"]["selected_fp_sha256"]
          and artifact["method"] == "gptq" and artifact["weight_bits"] == 4
          and artifact["format"] == "dequantized_state_dict" and not artifact["activation_quantization"],
          "different model artifact")
    selection = load(args.fp.parent / "fp_selection.json")
    check(selection == artifact["calibration"]["source"] and selection["weight_kind"] == "model"
          and selection["step"] == 100000 and selection["sha256"] == sha(args.fp), "wrong FP")
    check(set(artifact["layers"]) == set(artifact["quantized_parameters"]) ==
          {s+".weight" for s in calibration["scales"]} and len(artifact["layers"]) == 55,
          "different activation sites")
    provenance = artifact["calibration"]
    check(provenance["manifest_sha256"] == sha(args.manifest) and
          (provenance["acs_width"], provenance["acceleration"], provenance["seed"],
           provenance["sense_step"], provenance["samples"]) == (24, 4, 1, .8, 1)
          and len(provenance["cases"]) == len(calibration["cases"]) == 3, "wrong calibration")
    rows = []
    for i, (c, orig) in enumerate(zip(calibration["cases"], provenance["cases"])):
        v = train[c["train_index"]]
        check(c["train_index"] == p["calibration_records"][i] and all(c[k] == orig[k] for k in c)
              and orig["calls"] == p["stage_t"] and v["sha256"] == c["source_sha256"]
              and np.prod(v["kspace_shape"][-2:]) == pixels[i], "wrong calibration case")
        for j, (stage, t) in enumerate(p["stage_t"]):
            rows.append(dict(source_sha256=c["source_sha256"], trajectory="W4-ref", metric="squared_l2",
                             w4_sha256=p["w4_sha256"], activation_calibration_sha256=p["activation_calibration_sha256"],
                             call1=j+1, stage=stage, t=t, E4=errors[i,j,0], E8=errors[i,j,1]))
    return rows


def cases(args, plan):
    path = args.targets
    check(sha(path) == path.with_suffix(".sha256").read_text().split()[0], "M3 targets changed")
    target = source(argparse.Namespace(**{**vars(args), "cases":path}), plan)
    volumes = [v for v in load(args.manifest)["volumes"] if v["split"] == "val"]
    results = path.parent / "results"
    checks = read_csv(results / "verification.csv")
    verified = {v["key"]:v for v in checks}
    archives = [v for v in read_csv(results / "npz.csv") if v["model"] == "w4"]
    by_key = {v["key"]:v for v in archives}
    check(len(target) == len(checks) == len(verified) == len(archives) == len(by_key)
          and verified.keys() == by_key.keys(), "incomplete M3 inventory")
    output = []
    for item in load(path)["cases"]:
        v, j = volumes[item["row"]], item["slice"]
        q, archive = verified[item["key"]], by_key[item["key"]]
        check(v["sha256"] == item["source_sha256"] and (int(q["row"]), int(q["slice"])) == (item["row"], j)
              and q["order_equal"] == q["zf_pair_equal"] == "True"
              and archive["targets"] == sha(path) and archive["sha256"] == sha(Path(archive["path"])),
              "M3 provenance mismatch")
        shape = v["kspace_shape"][-2:]
        case = dict(source_sha256=v["sha256"], slice_index=j, group=v["group_id"], record_index=item["row"],
                    annotation_shape=shape, flip_y=False, rois=item["rois"], mask_sha256=item["mask_sha256"],
                    noise_sha256=q["noise_sha256"], reference_sha256=q["reference_sha256"],
                    acs_scale=float(q["acs_scale"]), cohort=item["cohort"], w4_npz=archive["path"],
                    w4_npz_sha256=archive["sha256"])
        check(all(not clipped and mask.sum() == roi["pixels"] > 0
                  for _,roi,mask,clipped in roi_eval.roi_masks(case, tuple(shape), tuple(shape))),
              "different ROI grid")
        with np.load(archive["path"], allow_pickle=False) as z:
            m = json.loads(z["metadata"].item())
            m4_plan.verify_trace(m["trace"])
            check(m["source_sha256"] == v["sha256"] and m["slice_index"] == j
                  and m["record_index"] == item["row"] and m["role"] == "evaluation" and m["split"] == "val"
                  and m["checkpoint_sha256"] == plan["w4_sha256"] and m["manifest_sha256"] == plan["manifest_sha256"]
                  and m["mask_sha256"] == case["mask_sha256"] == q["mask_sha256"] == hashlib.sha256(z["mask"].tobytes()).hexdigest()
                  and m["noise_sha256"] == case["noise_sha256"] and m["acs_scale"] == case["acs_scale"]
                  and m["source_fp_sha256"] == plan["protocol"]["selected_fp_sha256"]
                  and (m["seed"], m["sense_step"], m["acs_width"], m["coarse_samples"]) == (1,.8,24,1),
                  "M3 W4 mismatch")
        output.append(case)
    check(len(output) == len(target) and all(c["rois"] for c in output), "missing targets")
    return output


def prepare(args):
    old = load(args.previous_plan)
    matches = [f for f in (args.weights.parent/"recon").glob("*.npz") if sha(f) == old["trace_npz_sha256"]]
    check(len(matches) == 1, "missing or ambiguous frozen trace")
    args.w4_npz = matches[0]
    args.calibration = args.selection.with_name("activation_calibration.json")
    args.sensitivity = args.selection.with_name("sensitivity.csv")
    check(yaml.safe_load(args.protocol.read_text()) == old["protocol"], "protocol mismatch")
    rows = profile(args)
    validation = cases(args, old)
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    args.profile, args.cases = root/"profile.csv", root/"cases.json"
    args.out = root/"m42-plan"
    table(args.profile, rows)
    write_json(args.cases, validation)
    m42.plan(args)
    files = dict(m0=args.manifest, protocol=args.protocol, fp=args.fp, w4=args.weights,
                 w4_manifest=args.weights.parent/"manifest.json", calibration=args.calibration,
                 per_case=args.selection.with_name("per_case.csv"), sensitivity=args.sensitivity,
                 m41=args.selection, previous=args.previous_policy, previous_plan=args.previous_plan,
                 targets=args.targets, verification=args.targets.parent/"results/verification.csv",
                 archives=args.targets.parent/"results/npz.csv", trace=args.w4_npz, cases=args.cases,
                 profile=args.profile, preview=m42.PREVIEW, policies=args.out/"policies.json")
    write_json(root/"inputs.json", {k:sha(f) for k,f in files.items()})
    print("Frozen validation:", len({c["group"] for c in validation}), "exams,", len(validation),
          "slices,", sum(len(c["rois"]) for c in validation), "ROIs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "protocol", "targets", "selection", "previous-policy", "previous-plan",
                  "weights", "fp", "out"):
        parser.add_argument("--" + field, required=True, type=Path)
    prepare(parser.parse_args())
