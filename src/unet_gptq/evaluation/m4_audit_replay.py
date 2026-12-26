"""Rebuild private audit inputs from the frozen M3 and M4-2 Sigma validation archives.

Run separately from the train-only M4-S scale experiment. No model execution.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ..quantization.activation import BACKEND
from . import m4_audit, m4_plan, m4_sigma, roi_eval
from .paired import check, load, read_csv, sha, table, write_json

ARMS = ("P4", "P6_103")


def index(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        check(k not in result, "duplicate audit record")
        result[k] = row
    return result


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def images(run, i, case, hashes, proof, arms):
    ref = np.load(run/f"{i}.npy", allow_pickle=False)
    check(digest(ref) == case["reference_sha256"] and np.isfinite(ref).all()
          and np.isrealobj(ref) and (ref >= 0).all(), "invalid reference")
    values = {}
    for name in ("W4", *ARMS):
        if name == "W4":
            path, expected = Path(case["w4_npz"]), case["w4_npz_sha256"]
        else:
            record = proof[i, name]
            check(record["replay"] is True and record["sites"] == 55 and record["bits"] == arms[name],
                  "invalid replay")
            path, expected = run/name/f"{i}.npz", record["sha256"]
        check(sha(path) == expected, "changed archive")
        x, mask, meta, zf = roi_eval.load_npz(path, raw_zf=True)
        m4_plan.verify_trace(meta["trace"])
        check(meta["precision"] == "gptq_w4" and meta["checkpoint_sha256"] == hashes["w4"]
              and meta["source_fp_sha256"] == hashes["fp"] and meta["weight_kind"] == "model"
              and meta["split"] == "val" and meta["role"] == "evaluation"
              and digest(mask) == case["mask_sha256"] and x.shape == ref.shape == zf.shape
              and all(meta[k] == case[k] for k in ("source_sha256", "record_index", "slice_index",
                                                   "mask_sha256", "noise_sha256")), "invalid W4 pair")
        if name == "W4":
            check("activation_bits_by_call" not in meta, "quantized reference")
            baseline, original = meta, zf
            values["ZF"] = np.abs(zf).astype(float)
        else:
            check(all(meta[k] == baseline[k] for k in roi_eval.PAIR_KEYS) and np.array_equal(original, zf)
                  and meta["reference_sha256"] == case["reference_sha256"]
                  and meta["activation_bits_by_call"] == arms[name] and meta["execution_path"] == BACKEND
                  and meta["activation_calibration_sha256"] == hashes["calibration"], "policy mismatch")
        values[name] = x
    return ref, values


def rebuild(args):
    run = args.validation/"recon"
    stats = args.validation/"results/refined-stats"
    hashes = load(args.prepared/"inputs.json")
    verified = load(stats.parent/"verification.json")
    sigma = load(args.sigma/"manifest.json")
    inputs, _, _, _ = m4_sigma.inputs(args)
    check(all(sigma["provenance"][k] == v for k, v in inputs.items())
          and all(sha(args.sigma/f) == v for f, v in sigma["files"].items()), "changed sigma run")
    check(load(run/"inputs.json") == hashes == verified["inputs"]
          and sha(run/"replay.jsonl") == verified["replay"]
          and sha(args.sigma/"manifest.json") == load(run/"extension.json")["sigma"]
          and sha(args.prepared/"cases.json") == hashes["cases"]
          and sha(args.m3/"targets.json") == hashes["targets"]
          and sha(args.m3/"results/verification.csv") == hashes["verification"], "changed inputs")
    arms = load(run/"arms.json")
    for name in ARMS:
        policy = load(args.sigma/"candidate_policies"/f"{name}.json")
        check(arms[name] == policy["activation_bits_by_call"], "wrong policy")
    proof = index(map(json.loads, (run/"replay.jsonl").read_text().splitlines()),
                  lambda r: (r["index"], r["policy"]))
    cases = load(args.prepared/"cases.json")
    check(len(cases) == 157 and len(proof) == len(cases)*len(arms), "incomplete replay")

    def key(r):
        return int(r["row"]), int(r["slice"])

    def roi_key(r):
        # Sigma result CSV uses the position in cases.json for its slice column.
        return r["exam"], int(r["slice"]), int(r["roi"])

    targets = index(load(args.m3/"targets.json")["cases"], key)
    checks = index(read_csv(args.m3/"results/verification.csv"), key)
    boxes = index(read_csv(args.m3/"results/box_paired.csv"), lambda r: (*key(r), int(r["roi"])))
    failures = index(read_csv(stats/"failures.csv"), roi_key)
    contrasts = {n+"_minus_W4": n for n in ARMS}
    pairs = index((r for r in read_csv(stats/"boxes.csv") if r["comparison"] in contrasts),
                  lambda r: (*roi_key(r), contrasts[r["comparison"]]))
    check(len(boxes) == len(failures) == 377 and len(pairs) == 754, "wrong ROI coverage")
    wide = []
    for i, case in enumerate(cases):
        k = case["record_index"], case["slice_index"]
        check(all(targets[k][f] == case[f] for f in ("rois", "group", "source_sha256"))
              and all(checks[k][f] == case[f] for f in ("mask_sha256", "noise_sha256",
                                                        "reference_sha256", "cohort")), "changed ROI source")
        ref, values = images(run, i, case, hashes, proof, arms)
        for j, roi, mask, clipped in roi_eval.roi_masks(case, ref.shape, ref.shape):
            box = boxes.pop((*k, j))
            check(not clipped and box["id"] == str(roi["id"]) and json.loads(box["xywh"]) == roi["xywh"]
                  and int(box["pixels"]) == roi["pixels"] == mask.sum() and box["group"] == case["group"],
                  "changed box")
            rk = case["group"], i, j
            flags = failures.pop(rk)
            energy = np.sum(ref[mask]**2)
            check(energy > 0, "empty ROI")
            nmse = {n: np.sum((x[mask]-ref[mask])**2)/energy for n, x in values.items()}
            check(nmse["W4"] == float(box["refined_w4_roi_nmse"]) and nmse["ZF"] == float(box["zf_roi_nmse"])
                  and all(flags[n] == str(bool(nmse[n] > nmse["ZF"])) for n in ("W4", *ARMS)), "changed scores")
            for name in ARMS:
                pair = pairs.pop((*rk, name))
                check(pair["cohort"] == flags["cohort"] == box["cohort"] == case["cohort"]
                      and float(pair["candidate_roi_nmse"]) == nmse[name]
                      and float(pair["baseline_roi_nmse"]) == nmse["W4"], "changed policy score")
            if case["cohort"] == "additional":
                wide.append(dict(exam=case["group"], slice=case["slice_index"], roi=j, zf_roi_nmse=nmse["ZF"],
                                 w4_roi_nmse=nmse["W4"], p4_roi_nmse=nmse["P4"],
                                 p6_103_roi_nmse=nmse["P6_103"], clipped=False))
    keys = [{k: x[k] for k in ("exam", "slice", "roi")} for x in wide if x["w4_roi_nmse"] <= x["zf_roi_nmse"]]
    check(not boxes and not failures and not pairs and len(wide) == 340 and len(keys) == 146, "cohort drift")
    dest = args.out
    dest.mkdir()
    table(dest/"wide.csv", wide)
    table(dest/"frozen_keys.csv", keys)
    table(dest/"candidates.csv", [dict(policy="bin"+r["bin_id"], call0=r["call0"])
                                  for r in read_csv(args.sigma/"calls.csv")])
    result = m4_audit.roi(argparse.Namespace(wide=dest/"wide.csv", p4=None, bin6=None,
                                             frozen_keys=dest/"frozen_keys.csv"))
    scores = m4_audit.scores(argparse.Namespace(per_case=args.profile/"per_case.csv",
                             delta=sigma["normalized_epsilon"], candidates=dest/"candidates.csv"))
    for metric, name in zip(m4_audit.METRICS, ("P4", "P4", "P6_103"), strict=True):
        check(scores["metrics"][metric]["activation_bits_by_call"] == arms[name], "unexpected Sigma winner")
    write_json(dest/"roi.json", result)
    write_json(dest/"scores.json", scores)
    write_json(dest/"manifest.json", dict(wide_rows=len(wide), frozen_keys=len(keys),
               reconstructed_from="M3 frozen boxes and M4-2 replayed W4 passes, additional cohort",
               cases=hashes["cases"], targets=hashes["targets"], replay=verified["replay"], source=inputs,
               files={f.name: sha(f) for f in dest.iterdir()}))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("m3", "sigma", "validation", "prepared", "manifest", "trial", "profile", "previous",
                  "protocol", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    rebuild(parser.parse_args())
