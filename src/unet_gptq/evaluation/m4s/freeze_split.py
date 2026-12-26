"""Freeze phase-specific scales from the train-only M4-S fixed-reference profiles."""
import argparse
import json
import os
from pathlib import Path
from statistics import fmean

from .report import digest, load, read, require, verify

BASE, MSE = "layer_absmax", "logsnr_mse"
PHASES = ("coarse", "refine")
POLICIES = {"S0": (BASE, BASE), "S1": (MSE, MSE), "S2": (MSE, BASE), "S3": (BASE, MSE)}


def compare(errors):
    def evaluate(indices):
        results = {}
        for name, methods in POLICIES.items():
            exams = []
            for i in indices:
                coarse, refine = (errors[m, stage, "C12"][i] for m, stage in zip(methods, PHASES))
                exams.append(dict(coarse=coarse, refine=refine, overall=(100*coarse+20*refine)/120))
            results[name] = {k: fmean(row[k] for row in exams) for k in exams[0]}
            results[name]["by_exam"] = exams
        base = results["S0"]
        order = sorted(results, key=lambda n: (results[n]["overall"], n))
        for rank, n in enumerate(order, 1):
            row = results[n]
            row["rank"] = rank
            row["eligible"] = row["coarse"] < base["coarse"] and row["refine"] <= base["refine"]
            for trial, ref in zip(row["by_exam"], base["by_exam"]):
                trial["delta"] = {k: trial[k]-ref[k] for k in (*PHASES, "overall")}
        return next((n for n in order if results[n]["eligible"]), "S0"), results

    best, rows = evaluate(range(3))
    folds = []
    for skip in range(3):
        winner, scores = evaluate([i for i in range(3) if i != skip])
        folds.append(dict(excluded_position=skip, winner=winner,
                          ranks={n: r["rank"] for n, r in scores.items()}))
    return best, rows, folds


def freeze(root, out):
    _, _, _, errors = verify(root)
    best, rows, folds = compare(errors)
    bank = load(root/"fit/scales.json")
    original = load(root/"selected_scale.json")
    p = load(root/"baseline/policy.json")
    proof = original["provenance"]
    design = load(root/"design.json")
    calibration = root/"baseline/activation_calibration.json"
    cases = load(calibration)["cases"]
    require(digest(calibration) == proof["calibration"] and proof["w4"] == p["w4_sha256"]
            and [c["source_sha256"] for c in cases] == p["train_source_sha256"]
            and bank["tables"][BASE]["all"] == p["scales"], "calibration mismatch")
    methods = dict(zip(PHASES, POLICIES[best]))
    tables = {s: {} for s in PHASES}
    calls = []
    bits = original["activation_bits_by_call"]
    for j, (stage, t) in enumerate(p["stage_t"]):
        require(stage == ("coarse" if j < 100 else "refine"), "wrong phase")
        group = bank["groups"]["logsnr"][j]
        key = group if methods[stage] == MSE else "all"
        tables[stage][key] = bank["tables"][methods[stage]][key]
        calls.append(dict(call0=j, stage=stage, t=t, logsnr_group=group, scale_group=key))
    require(len(calls) == len(bits) == 120, "wrong schedule")
    artifact = dict(schema="m4s-phase-v1", selected=best, methods=methods, scales=tables,
        integer_bounds=p["integer_bounds"], zero_point=p["zero_point"], reference=p["trajectory"],
        logsnr_edges=design["logsnr_edges"], edge_side=design["edge_side"], calls=calls,
        calibration_cases=cases, source_sha256={k: proof[k] for k in
            ("calibration", "w4", "fp", "m0", "fit", "scheduler", "design", "protocol")},
        profile_sha256={m: digest(root/"profile-fixed"/m/"per_case.csv") for m in (BASE, MSE)},
        selection=dict(split="train", fixed_c12=bits, policies=POLICIES,
            criterion="coarse < S0 and refine <= S0, minimize equal-exam mean of 120 SSEs, tie by ID, fallback S0",
            results=rows, leave_one_out_fixed_scales=folds))
    out.mkdir()
    path = out/"frozen_scale.json"
    path.write_text(json.dumps(artifact, indent=2, allow_nan=False)+"\n")
    path.with_suffix(".sha256").write_text(f"{digest(path)}  {path.name}\n")
    for name, row in rows.items():
        print(name, *(round(row[k], 3) for k in (*PHASES, "overall")), row["eligible"])
    print("Selected", best, "folds", [f["winner"] for f in folds])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    freeze(args.root, args.out)
