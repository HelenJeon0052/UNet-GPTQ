"""Read-only M4-S ROI and score checks. Python 3.10+, standard library only."""
import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean

METRICS = ("squared_l2", "ref_relative", "normalized_squared_l2")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    require(rows, "empty CSV")
    return rows


def number(row, field, *, positive=False):
    x = float(row[field])
    require(math.isfinite(x) and (x > 0 if positive else x >= 0), "invalid " + field)
    return x


def keyed(path):
    result = {}
    for row in read(path):
        key = row["exam"], int(row["slice"]), int(row["roi"])
        require(key[0] and min(key[1:]) >= 0 and key not in result, "invalid or duplicate ROI key")
        require(row.get("weight_kind", "model") == "model" and row.get("split", "val") == "val"
                and row.get("role", "evaluation") == "evaluation"
                and row.get("stage", "refined") == "refined", "wrong ROI cohort or stage")
        flag = row.get("clipped", "false").strip().lower()
        require(flag in ("true", "false", "0", "1"), "invalid clipping flag")
        result[key] = None if flag in ("true", "1") else row
    return result


def roi(args):
    if args.wide:
        require(not (args.p4 or args.bin6), "use wide or three separate tables")
        tables = [keyed(args.wide)] * 3
        fields = ("w4_roi_nmse", "p4_roi_nmse", "p6_103_roi_nmse")
    else:
        require(args.w4 and args.p4 and args.bin6, "need W4, P4 and Bin 6")
        tables = list(map(keyed, [args.w4, args.p4, args.bin6]))
        fields = ("w4_roi_nmse", "selective_a8_roi_nmse", "selective_a8_roi_nmse")
    require(all(t.keys() == tables[0].keys() for t in tables), "unpaired ROI tables")
    data = {}
    for key in tables[0]:
        rows = [t[key] for t in tables]
        if None in rows:
            require(all(r is None for r in rows), "different clipping status")
            continue
        z = number(rows[0], "zf_roi_nmse")
        require(all(number(r, "zf_roi_nmse") == z for r in rows), "ZF mismatch")
        data[key] = (z, *(number(r, f) for r, f in zip(rows, fields)))
    passed = {k: v for k, v in data.items() if v[1] <= v[0]}
    require(passed, "empty W4 pass set")
    if args.frozen_keys:
        fixed = keyed(args.frozen_keys)
        require(fixed.keys() == passed.keys() and all(fixed.values()), "frozen denominator changed")
    groups = defaultdict(list)
    for k, values in passed.items():
        groups[k[0]].append(values)
    out = dict(eligible=len(data), clipped=len(tables[0])-len(data), denominator=len(passed),
               exams=len(groups), frozen_checked=bool(args.frozen_keys),
               bin6_rescued=sum(p > z >= b for z, _, p, b in passed.values()),
               bin6_new_failures=sum(p <= z < b for z, _, p, b in passed.values()))
    for name, i in (("p4", 2), ("bin6", 3)):
        excess = [[x[i]-x[0] for x in group] for group in groups.values()]
        flat = [d for group in excess for d in group]
        count = sum(d > 0 for d in flat)
        out[name+"_failed"] = count
        out[name+"_failure_pct"] = 100*count/len(flat)
        out[name+"_exam_failure_pct"] = 100*fmean(fmean(d > 0 for d in group) for group in excess)
        out[name+"_excess_roi"] = fmean(flat)
        out[name+"_excess_exam"] = fmean(map(fmean, excess))
    return out


def ranking(values):
    return sorted(range(len(values)), key=lambda j: (-values[j], j))


def candidates(path):
    result = defaultdict(list)
    if path:
        for row in read(path):
            result[row["policy"]].append(int(row["call0"]))
        for name, calls in result.items():
            require(name and len(set(calls)) == len(calls) == 12 and min(calls) >= 0
                    and max(calls) < 120, "invalid candidate")
            calls.sort()
    return dict(result)


def scores(args):
    require(math.isfinite(args.delta) and args.delta >= 0, "invalid delta")
    measurements, trace = defaultdict(dict), {}
    for row in read(args.per_case):
        i, j = int(row["train_index"]), int(row["call_index"])
        require(i >= 0 and 0 <= j < 120 and j not in measurements[i], "duplicate or invalid observation")
        stage = row["stage"], int(row["t"])
        require(stage == trace.setdefault(j, stage) and stage[0] == ("coarse" if j < 100 else "refine")
                and 0 <= stage[1] < 1000, "different stage or time")
        e4, e8 = number(row, "E4"), number(row, "E8")
        energy = number(row, "ref_energy", positive=True)
        diff = e4-e8
        if "E4_minus_E8" in row:
            require(math.isclose(diff, float(row["E4_minus_E8"]), rel_tol=1e-12), "wrong gain")
        values = diff, (math.sqrt(e4)-math.sqrt(e8))/math.sqrt(energy), diff/(energy+args.delta)
        require(all(map(math.isfinite, values)), "nonfinite gain")
        measurements[i][j] = values
    require(len(measurements) == 3 and all(len(d) == 120 for d in measurements.values()), "expected 3 x 120")
    policies = candidates(args.candidates)
    out = dict(delta=args.delta, metrics={}, identical_policies=[
        [a, b] for a, b in combinations(policies, 2) if policies[a] == policies[b]])
    for column, metric in enumerate(METRICS):
        cases = [[d[j][column] for j in range(120)] for d in measurements.values()]
        avg = list(map(fmean, zip(*cases)))
        order = ranking(avg)
        gap = avg[order[11]] - avg[order[12]]
        sets = [set(ranking(s)[:12]) for s in cases]
        top = set(order[:12])
        result = dict(ranked_call0=order, scores=avg, top12=sorted(top), cutoff_gap=gap,
                      cutoff_gap_pct=100*gap/abs(avg[order[11]]) if avg[order[11]] != 0 else None,
                      common_top12=len(set.intersection(*sets)),
                      overlap_with_pooled=sorted(len(s & top) for s in sets))
        if policies:
            def by_policy(x):
                return {k: math.fsum(x[j] for j in calls) for k, calls in policies.items()}
            def ordered(x):
                return sorted(x, key=lambda k: (-x[k], k))
            sums = by_policy(avg)
            winner = ordered(sums)[0]
            result.update(candidate_sums=sums, candidate_rank=ordered(sums), selected=winner,
                          activation_bits_by_call=[8 if j in policies[winner] else 4 for j in range(120)],
                          leave_one_out=sorted(ordered(by_policy(list(map(fmean, zip(*pair)))))[0]
                                               for pair in combinations(cases, 2)))
        out["metrics"][metric] = result
    out["top12_overlap"] = {a+"_vs_"+b: len(set(out["metrics"][a]["top12"])
                                           & set(out["metrics"][b]["top12"]))
                            for a, b in combinations(METRICS, 2)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(dest="job", required=True)
    rr = jobs.add_parser("roi")
    source = rr.add_mutually_exclusive_group(required=True)
    for name in ("wide", "w4"):
        source.add_argument("--"+name, type=Path)
    for name in ("p4", "bin6", "frozen-keys"):
        rr.add_argument("--"+name, type=Path)
    ss = jobs.add_parser("scores")
    ss.add_argument("--per-case", type=Path, required=True)
    ss.add_argument("--delta", type=float, required=True)
    ss.add_argument("--candidates", type=Path)
    args = parser.parse_args()
    print(json.dumps((scores if args.job == "scores" else roi)(args), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
