"""Analyze M4-1 calibration CSVs and an earlier A4-trajectory relative-L2 policy.

This module needs only NumPy and SciPy. It never reads validation images or scores.
All stored call indices are zero-based. Display numbers and ranks start at one.
"""
import argparse
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def ordinal(scores):
    """Rank descending, resolving equal scores by the original call order."""
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    return np.argsort(order) + 1


def compare(left, right, budget):
    """Use average ranks for Spearman and tie-adjusted Kendall tau-b."""
    if len(left) != len(right) or not 1 <= budget <= len(left):
        raise ValueError("Invalid rank comparison")
    constant = np.ptp(left) == 0 or np.ptp(right) == 0
    a, b = (set(np.flatnonzero(ordinal(x) <= budget).tolist()) for x in (left, right))
    return dict(spearman=None if constant else float(spearmanr(left, right).statistic),
                kendall_tau_b=None if constant else float(kendalltau(left, right).statistic),
                overlap=len(a & b), jaccard=len(a & b) / len(a | b),
                common_call_indices=sorted(a & b))


def distribution(scores, selected):
    minimum, q1, median, q3, maximum = np.percentile(scores, [0, 25, 50, 75, 100])
    return dict(calls=len(scores), selected=int(selected.sum()), mean=float(scores.mean()),
                minimum=minimum, q1=q1, median=median, q3=q3, maximum=maximum,
                positive=int((scores > 0).sum()), zero=int((scores == 0).sum()),
                negative=int((scores < 0).sum()), positive_sum=float(scores.clip(min=0).sum()))


def analyze(errors, energy, pixels, old, records, schedule, budget):
    """Return call comparisons, individual rankings, cumulative gains and summary."""
    n, k = len(records), len(schedule)
    errors, energy, pixels, old = map(lambda a: np.asarray(a, dtype=float), (errors, energy, pixels, old))
    if (n == 0 or n != len(set(records)) or not 1 <= budget <= k
            or errors.shape != (n, k, 2) or energy.shape != (n, k)
            or pixels.shape != (n,) or old.shape != (k, 2)
            or not all(np.isfinite(x).all() for x in (errors, energy, pixels, old))
            or (errors < 0).any() or (old < 0).any() or (energy <= 0).any() or (pixels <= 0).any()):
        raise ValueError("Incomplete or invalid call measurements")

    gain = errors[:, :, 0] - errors[:, :, 1]
    primary = gain.mean(axis=0)
    # A complex pixel contributes both real and imaginary squared errors.
    mse = (gain / pixels[:, None]).mean(axis=0)
    previous = old[:, 0] - old[:, 1]
    relative = ((np.sqrt(errors[:, :, 0]) - np.sqrt(errors[:, :, 1])) / np.sqrt(energy)).mean(axis=0)
    scores = dict(sse=primary, mse=mse, old_relative=previous, ref_relative=relative)
    ranks = {name: ordinal(x) for name, x in scores.items()}
    individual = np.stack([ordinal(x) for x in gain])
    votes = (individual <= budget).sum(axis=0)
    top = ranks["sse"] <= budget
    stages = np.array([stage for stage, _ in schedule])
    positive = primary.clip(min=0)
    total = float(positive.sum())
    summary = dict(
        cases=n, calls=k, budget=budget, pixels_per_case=pixels.astype(int).tolist(),
        comparisons={f"{a}_vs_{b}": compare(scores[a], scores[b], budget)
                     for a, b in [("old_relative", "sse"), ("ref_relative", "sse"),
                                  ("old_relative", "ref_relative"), ("mse", "sse")]},
        stages={s: distribution(primary[stages == s], top[stages == s]) for s in dict.fromkeys(stages)},
        pairwise={f"{records[i]}_vs_{records[j]}": compare(gain[i], gain[j], budget)
                  for i, j in combinations(range(n), 2)},
        case_vs_pooled={str(r): compare(gain[i], primary, budget) for i, r in enumerate(records)},
        top_call_indices={name: np.flatnonzero(r <= budget).tolist() for name, r in ranks.items()},
        case_top_call_indices={str(r): np.flatnonzero(individual[i] <= budget).tolist()
                               for i, r in enumerate(records)},
        vote_histogram=np.bincount(votes, minlength=n + 1).tolist(),
        unanimous_call_indices=np.flatnonzero(votes == n).tolist(),
        total_positive_gain=total, selected_positive_gain=float(positive[top].sum()),
        positive_gain_share=float(positive[top].sum()) / total if total else None)

    calls, cases, cumulative = [], [], []
    for j, (stage, t) in enumerate(schedule):
        base = dict(call_index=j, call_number=j+1, stage=stage, t=t)
        row = dict(base, top_votes=int(votes[j]))
        for name, x in scores.items():
            row[name + "_gain"] = float(x[j])
            row[name + "_rank"] = int(ranks[name][j])
        calls.append(row)
        for i, record in enumerate(records):
            cases.append(dict(base, train_index=record, gain=float(gain[i, j]),
                              rank=int(individual[i, j]), selected=bool(individual[i, j] <= budget)))
    running = 0.0
    for row in sorted(calls, key=lambda r: r["sse_rank"]):
        running += max(row["sse_gain"], 0.0)
        cumulative.append(dict(row, cumulative_positive=running, share=running / total if total else None))
    return calls, cases, cumulative, summary


def read_inputs(folder, previous):
    policy = json.loads((folder / "policy.json").read_text())
    prior = json.loads(previous.read_text())
    for field in ("w4_sha256", "manifest_sha256", "stage_t", "calibration_records", "budget",
                  "backend", "protocol", "calibration", "zero_point", "integer_bounds"):
        if policy[field] != prior[field]:
            raise ValueError(f"Existing policy mismatch: {field}")
    if (policy["experiment"] != "M4-1" or prior["relative_l2_columns"] != ["A4", "A8"]
            or set(policy["scales"]) != set(prior["scales"])):
        raise ValueError("Unexpected profile, relative-L2 columns or activation sites")
    for name, field in [("per_case.csv", "per_case_sha256"), ("sensitivity.csv", "sensitivity_sha256"),
                        ("activation_calibration.json", "activation_calibration_sha256")]:
        if digest(folder / name) != policy[field]:
            raise ValueError(f"File checksum mismatch: {name}")
    records, schedule = policy["calibration_records"], policy["stage_t"]
    n, k = len(records), len(schedule)
    errors = np.empty((n, k, 2))
    energy = np.full((n, k), np.nan)
    pixels = np.zeros(n, dtype=int)
    with (folder / "per_case.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            i = records.index(int(row["train_index"]))
            j = int(row["call_index"])
            size = int(row["pixels"])
            if (not 0 <= j < k or not np.isnan(energy[i, j]) or size <= 0 or pixels[i] not in (0, size)
                    or schedule[j] != [row["stage"], int(row["t"])]
                    or int(row["slice_index"]) != policy["protocol"]["slice_index"]):
                raise ValueError("Duplicate or mismatched calibration measurement")
            pixels[i] = size
            errors[i, j] = float(row["E4"]), float(row["E8"])
            energy[i, j] = float(row["ref_energy"])
    if not np.isfinite(energy).all():
        raise ValueError("Incomplete call table")
    return policy, prior, errors, energy, pixels


def run(folder, previous, out):
    policy, prior, errors, energy, pixels = read_inputs(folder, previous)
    calls, cases, cumulative, summary = analyze(
        errors, energy, pixels, prior["calibration_mean_relative_l2"],
        policy["calibration_records"], policy["stage_t"], policy["budget"])
    for name, saved in [("sse", policy), ("old_relative", prior)]:
        if summary["top_call_indices"][name] != saved["b1_calls_zero_based"]:
            raise ValueError(f"Recomputed {name} calls differ from stored selection")
    np.testing.assert_allclose([r["sse_gain"] for r in calls], policy["sensitivity"], rtol=1e-12, atol=1e-12)
    summary.update(profile_sha256=digest(folder / "policy.json"), previous_sha256=digest(previous),
                   scales_equal=prior["scales"] == policy["scales"])
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in [("rankings", calls), ("case_ranks", cases), ("cumulative", cumulative)]:
        with (out / (name + ".csv")).open("x", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--previous-policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.profile, args.previous_policy, args.out)
