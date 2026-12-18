"""Verify a W4 trace and freeze activation schedules before validation scoring."""
import argparse
import json
from pathlib import Path

import numpy as np

from unet_gptq.evaluation.paired import check, load, read_csv, sha, table, write_json

SEEDS = (101, 102, 103, 104, 105)
COARSE, REFINE, BUDGET = 100, 20, 12
TOTAL = COARSE + REFINE


def grid(n):
    # Match the sampler's cumulative rounding without importing the training stage.
    pos, times = 0., []
    for _ in range(n):
        times.append(round(pos))
        pos += 999 / (n - 1)
    return times


def calls():
    times = grid(COARSE)[::-1] + grid(500)[:REFINE][::-1]
    return [dict(call0=i, call1=i + 1, stage="coarse" if i < COARSE else "refine", t=t)
            for i, t in enumerate(times)]


def verify_trace(rows):
    check(len(rows) == TOTAL, "trace must contain 120 calls")
    for r, spec in zip(rows, calls()):
        check((r["stage"], r["t"], r["sample"], r["draw"]) ==
              (spec["stage"], spec["t"], 0, spec["call1"]),
              f"trace mismatch at call0={spec['call0']}")


def trace(path, manifest):
    with np.load(path, allow_pickle=False) as f:
        m = json.loads(f["metadata"].item())
    required = dict(split="val", role="evaluation", step=100000, weight_kind="model",
                    precision="gptq_w4", seed=1, sampler="coarse_refine", acs_width=24,
                    coarse_samples=1, sense_step=0.8, training_timesteps=1000,
                    manifest_sha256=sha(manifest))
    for k, v in required.items():
        check(m.get(k) == v, "W4 source mismatch: " + k)
    check("activation_bits_by_call" not in m, "use W4 before activation quantization")
    val = [v for v in load(manifest)["volumes"] if v["split"] == "val"]
    i = m["record_index"]
    check(type(i) is int and 0 <= i < len(val) and val[i]["sha256"] == m["source_sha256"]
          and 0 <= m["slice_index"] < val[i]["kspace_shape"][0], "trace outside M0 validation")
    verify_trace(m["trace"])
    return m


def checked_indices(indices):
    check(len(indices) == BUDGET and all(type(i) is int and 0 <= i < TOTAL for i in indices)
          and len(set(indices)) == BUDGET, f"expected {BUDGET} distinct call0 indices in [0, {TOTAL})")
    return sorted(indices)


def train_selection(selection, volumes, checkpoint, calibration_hash):
    check(selection["w4_sha256"] == checkpoint
          and selection["activation_calibration_sha256"] == calibration_hash, "calibration provenance")
    sources = selection["train_source_sha256"]
    check(sources and len(sources) == len(set(sources)), "empty or repeated calibration set")
    train = [v for v in volumes if v["split"] == "train"]
    other = [v for v in volumes if v["split"] != "train"]
    records = selection["calibration_records"]
    check(all(type(i) is int and 0 <= i < len(train) for i in records)
          and sources == [train[i]["sha256"] for i in records]
          and set(sources).isdisjoint(v["sha256"] for v in other), "calibration outside train")
    groups = {train[i]["group_id"] for i in records}
    check(len(groups) == len(records) and groups.isdisjoint(v["group_id"] for v in other),
          "repeated or held-out calibration exam")
    selected = selection["selected_calls"]
    spec = calls()
    chosen = checked_indices([r["call0"] for r in selected])
    for row in selected:
        expected = spec[row["call0"]]
        check(all(row[k] == expected[k] for k in expected), "call identity mismatch")
    check(selection["budget"] == BUDGET and chosen == selection["b1_calls_zero_based"],
          "frozen selection mismatch")
    return chosen


def verify_ranking(path, selection, chosen):
    check(sha(path) == selection["sensitivity_sha256"], "sensitivity checksum mismatch")
    rows = read_csv(path)
    check(len(rows) == TOTAL and len(selection["sensitivity"]) == TOTAL, "incomplete sensitivity")
    for spec, row, score in zip(calls(), rows, selection["sensitivity"]):
        check((int(row["call_index"]), row["stage"], int(row["t"])) ==
              (spec["call0"], spec["stage"], spec["t"]), "sensitivity call mismatch")
        check(np.isfinite(score) and float(row["S_j"]) == score, "sensitivity score mismatch")
    order = sorted(range(TOTAL), key=lambda i: (-selection["sensitivity"][i], i))
    check(sorted(order[:BUDGET]) == chosen, "selection differs from sensitivity top 12")
    for rank, i in enumerate(order, 1):
        check(int(rows[i]["rank"]) == rank and rows[i]["selected_a8"] == str(rank <= BUDGET),
              "incorrect sensitivity rank or A8 flag")


def previous_selection(previous, selection):
    # The older B1 has mean relative-L2 errors but no M4-1 calibration sidecar.
    for key in ("w4_sha256", "manifest_sha256", "protocol", "calibration_records", "stage_t",
                "backend", "budget", "scales", "zero_point", "integer_bounds", "calibration"):
        check(previous[key] == selection[key], "previous policy mismatch: " + key)
    chosen = checked_indices(previous["b1_calls_zero_based"])
    errors = np.asarray(previous["calibration_mean_relative_l2"], dtype=float)
    check(previous["relative_l2_columns"] == ["A4", "A8"] and errors.shape == (TOTAL, 2)
          and np.isfinite(errors).all() and (errors >= 0).all(), "invalid previous relative L2")
    gain = errors[:, 0] - errors[:, 1]
    order = sorted(range(TOTAL), key=lambda i: (-gain[i], i))
    check(chosen == sorted(order[:BUDGET]), "previous policy differs from relative L2 top 12")
    return chosen


def schedules(selected, previous=None):
    """B1 uses all selected calls. B2 draws globally, B3 only in coarse, B4 replays old B1."""
    def bits(indices):
        return [8 if i in indices else 4 for i in range(TOTAL)]

    out = {"B0": bits([]), "B1": bits(checked_indices(selected))}
    for arm, count in ((2, TOTAL), (3, COARSE)):
        for seed in SEEDS:
            rng = np.random.Generator(np.random.PCG64([seed, arm, 0]))
            indices = rng.choice(count, size=BUDGET, replace=False).tolist()
            out[f"B{arm}_{seed}"] = bits(indices)
    if previous is not None:
        out["B4"] = bits(checked_indices(previous))
    return out


def build_plan(args, metadata):
    selection = load(args.selection)
    calibration = load(args.calibration)
    calibration_hash = sha(args.calibration)
    manifest_hash = sha(args.manifest)
    check(selection["manifest_sha256"] == calibration["manifest_sha256"] == manifest_hash,
          "calibration manifest mismatch")
    check(selection["stage_t"] == [[r["stage"], r["t"]] for r in calls()], "schedule mismatch")
    check(selection["protocol"]["selected_fp_sha256"] == metadata["source_fp_sha256"],
          "different FP source")
    check(calibration["w4_sha256"] == metadata["checkpoint_sha256"]
          and calibration["scales"] == selection["scales"]
          and calibration["zero_point"] == selection["zero_point"]
          and calibration["method"] == selection["calibration"], "activation calibration mismatch")
    check([c["source_sha256"] for c in calibration["cases"]] == selection["train_source_sha256"]
          and [c["train_index"] for c in calibration["cases"]] == selection["calibration_records"]
          and selection["calibration_records"] == selection["protocol"]["calibration_records"]
          and all(c["slice_index"] == selection["protocol"]["slice_index"] for c in calibration["cases"]),
          "calibration cases mismatch")
    chosen = train_selection(selection, load(args.manifest)["volumes"],
                             metadata["checkpoint_sha256"], calibration_hash)
    sensitivity = args.sensitivity or args.selection.with_name("sensitivity.csv")
    verify_ranking(sensitivity, selection, chosen)
    previous = None
    if args.previous_policy:
        previous = previous_selection(load(args.previous_policy), selection)
    return dict(manifest_sha256=manifest_hash, w4_sha256=metadata["checkpoint_sha256"],
                selection_sha256=sha(args.selection), activation_calibration_sha256=calibration_hash,
                sensitivity_sha256=sha(sensitivity), trace_npz_sha256=sha(args.w4_npz),
                previous_policy_sha256=sha(args.previous_policy) if args.previous_policy else None,
                protocol=selection["protocol"], b1_calls_zero_based=chosen, b4_calls_zero_based=previous,
                seeds=list(SEEDS), numpy=np.__version__, calls=calls(),
                activation_bits_by_call=schedules(chosen, previous))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "w4-npz", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--selection", type=Path, help="M4-1 policy.json")
    parser.add_argument("--calibration", type=Path, help="M4-1 activation_calibration.json")
    parser.add_argument("--sensitivity", type=Path, help="Defaults to sensitivity.csv next to selection")
    parser.add_argument("--previous-policy", type=Path, help="Include old relative-L2 B1 as fixed B4")
    args = parser.parse_args()
    check(bool(args.selection) == bool(args.calibration), "provide both selection and calibration")
    check(args.selection or not (args.previous_policy or args.sensitivity), "missing train selection")
    metadata = trace(args.w4_npz, args.manifest)
    plan = build_plan(args, metadata) if args.selection else None
    args.out.mkdir(parents=True, exist_ok=False)
    table(args.out / "calls.csv", calls())
    if plan is None:
        print(f"Verified {TOTAL} calls. No policies created without train evidence.")
        return
    bits = plan["activation_bits_by_call"]
    table(args.out / "a8_locations.csv", [dict(policy=name, **c) for name, arm in bits.items()
                                          for c in plan["calls"] if arm[c["call0"]] == 8])
    write_json(args.out / "plan.json", plan)
    print(f"Verified {TOTAL} calls and wrote {len(bits)} schedules to {args.out}")


if __name__ == "__main__":
    main()
