"""M4-1 train-only S2 remeasurement from frozen W4-ref observations."""
import argparse
import os
from itertools import combinations
from pathlib import Path

import numpy as np

from .. import m4_plan, m4_sigma
from ..paired import check, load, read_csv, sha, table, write_json
from .freeze_split import BASE, MSE
from .report import verify

LABELS = {"squared_l2": "Squared L2", "relative_l2": "Relative L2",
          "normalized_squared_l2": "Normalized Squared L2"}


def inputs(args):
    root, path = args.root, args.frozen
    check(path.with_suffix(".sha256").read_text().split() == [sha(path), path.name], "S2 checksum")
    s = load(path)
    check(s["selected"] == "S2" and s["selection"]["split"] == "train"
          and s["methods"] == {"coarse": MSE, "refine": BASE}
          and s["reference"] == "W4-ref FP32 activations", "wrong scale policy")
    hashes, arms, _, _ = m4_sigma.inputs(args)
    verify(root)
    bank = load(root/"fit/scales.json")
    proof = load(root/"selected_scale.json")["provenance"]
    prev = load(args.sigma/"manifest.json")
    original = load(args.profile/"policy.json")
    check(all(proof[k] == prev["provenance"][k] == v for k, v in hashes.items())
          and all(proof[k] == v for k, v in s["source_sha256"].items())
          and proof["scheduler"] == prev["provenance"]["alpha_bar"]
          and s["integer_bounds"] == original["integer_bounds"] and s["zero_point"] == 0
          and s["calibration_cases"] == load(args.profile/"activation_calibration.json")["cases"]
          and arms["C12"] == s["selection"]["fixed_c12"], "source mismatch")
    check(sha(args.sigma/"calls.csv") == prev["files"]["calls.csv"], "changed sigma trace")
    sigma = read_csv(args.sigma/"calls.csv")
    logsnr = np.array([float(r["log_snr"]) for r in sigma])
    edges, ids = m4_sigma.binning(logsnr, "quantile")
    check(prev["binning"] == dict(coordinate="log_snr", method="quantile", bins=10, edges=edges,
                                  boundary="right", quantile_method="linear")
          and np.all(np.bincount(ids, minlength=10) == 12), "sigma bins changed")
    groups = np.searchsorted(s["logsnr_edges"], logsnr, side=s["edge_side"])
    for j, (c, spec, old) in enumerate(zip(s["calls"], m4_plan.calls(), sigma, strict=True)):
        stage = spec["stage"]
        expected = j, stage, spec["t"]
        key = f"s{groups[j]}" if stage == "coarse" else "all"
        check((c["call0"], c["stage"], c["t"]) == expected == (int(old["call0"]), old["stage"], int(old["t"]))
              and int(old["bin_id"]) == ids[j] and c["logsnr_group"] == f"s{groups[j]}"
              and c["scale_group"] == key and s["scales"][stage][key] == bank["tables"][s["methods"][stage]][key],
              "call or scale mismatch")
    profiles = {}
    for name in (BASE, MSE):
        source = root/"profile-fixed"/name/"per_case.csv"
        check(sha(source) == s["profile_sha256"][name], "changed observations")
        profiles[name] = read_csv(source)
    records = []
    for i, case in enumerate(s["calibration_cases"]):
        for j, c in enumerate(s["calls"]):
            row = profiles[s["methods"][c["stage"]]][120*i+j]
            check((int(row["train_index"]), int(row["slice_index"]), int(row["call_index"]),
                   row["stage"], int(row["t"])) == (case["train_index"], case["slice_index"], j, c["stage"], c["t"]),
                  "observation not paired")
            records.append(row)
    check(len(records) == 360 and len({r["train_index"] for r in records}) == 3, "wrong training set")
    provenance = dict(frozen_scale=sha(path), sources=s["source_sha256"], profile=s["profile_sha256"],
                      sigma_manifest=sha(args.sigma/"manifest.json"), sigma_calls=sha(args.sigma/"calls.csv"),
                      runner=sha(Path(__file__)))
    return records, ids, arms["C12"], prev, provenance


def metrics(x):
    check(x.shape == (3, 120, 3) and np.isfinite(x).all() and (x >= 0).all()
          and (x[:, :, 2] > 0).all(), "missing or invalid E4, E8, D")
    a, b, d = x.transpose(2, 0, 1)
    result = dict(squared_l2=a-b, relative_l2=np.sqrt(a/d)-np.sqrt(b/d), normalized_squared_l2=(a-b)/d)
    check(all(np.isfinite(v).all() for v in result.values()), "nonfinite sensitivity")
    return result


def rank(values):
    return np.argsort(-values, kind="stable").tolist()


def choose(values, ids):
    order = rank(values)
    sums = np.bincount(ids, weights=values, minlength=10)
    choices = m4_sigma.subsets(np.bincount(ids, minlength=10), sums)
    bins = m4_sigma.select(choices, 12)
    check(len(bins) == 1 and choices[bins][0] == 12, "sigma selector did not spend 12 calls")
    return order, sums, bins[0]


def bits(indices):
    chosen = set(indices)
    check(len(chosen) == 12 and min(chosen) >= 0 and max(chosen) < 120, "wrong A8 budget")
    return [8 if j in chosen else 4 for j in range(120)]


def analyze(records, ids, c12, epsilon):
    x = np.array([[float(r[k]) for k in ("E4", "E8", "ref_energy")] for r in records]).reshape(3, 120, 3)
    raw = metrics(x)
    calls = [dict(**c, bin_id=int(ids[j]), mean_E4=x[:, j, 0].mean(), mean_E8=x[:, j, 1].mean())
             for j, c in enumerate(m4_plan.calls())]
    bins = [dict(bin_id=i, calls=int((ids == i).sum()), coarse=int((ids[:100] == i).sum()),
                 refine=int((ids[100:] == i).sum())) for i in range(10)]
    stability, summary = [], {}
    policies = {"C12": c12, "legacy_bin6": bits(np.flatnonzero(ids == 6))}
    old = {j for j, b in enumerate(c12) if b == 8}
    for label, cases in raw.items():
        avg = cases.mean(axis=0)
        order, sums, winner = choose(avg, ids)
        top = order[:12]
        for n, j in enumerate(order, 1):
            calls[j].update({label: avg[j], label+"_rank": n})
        for n, i in enumerate(rank(sums), 1):
            bins[i].update({label+"_sum": sums[i], label+"_mean": sums[i]/12, label+"_rank": n})
        policies[label+"_top12"] = bits(top)
        policies[label+"_sigma"] = bits(np.flatnonzero(ids == winner))
        singles, loo, wins = [], [], []
        for kind in ("single", "leave_one_out"):
            for i in range(3):
                v = cases[i] if kind == "single" else np.delete(cases, i, axis=0).mean(axis=0)
                fold, _, chosen = choose(v, ids)
                overlap = len(set(top).intersection(fold[:12]))
                stability.append(dict(metric=label, mode=kind, position=i, overlap=overlap,
                                      top12_call0=" ".join(map(str, fold[:12])), sigma_bin=chosen,
                                      sigma_matches=winner == chosen))
                if kind == "single":
                    singles.append(set(fold[:12]))
                else:
                    loo.append(overlap)
                    wins.append(chosen)
        gap = float(avg[top[-1]]-avg[order[12]])
        summary[label] = dict(top12_call0=top, overlap_c12=len(old.intersection(top)),
                              coarse=sum(j < 100 for j in top), refine=sum(j >= 100 for j in top),
                              gap=gap, gap_pct=100*gap/abs(avg[top[-1]]) if avg[top[-1]] else None,
                              common_three=len(set.intersection(*singles)), sigma_bin=winner,
                              loo_overlap=loo, loo_bins=wins, loo_bin_matches=wins.count(winner))
    legacy = (raw["squared_l2"]/(x[:, :, 2]+epsilon)).mean(axis=0)
    order, _, winner = choose(legacy, ids)
    norm = summary["normalized_squared_l2"]
    details = dict(metrics=summary, delta=0., legacy_delta=epsilon,
                   same_normalized_top12=order[:12] == norm["top12_call0"],
                   same_normalized_bin=winner == norm["sigma_bin"],
                   overlap={a+"_vs_"+b: len(set(summary[a]["top12_call0"]).intersection(summary[b]["top12_call0"]))
                            for a, b in combinations(LABELS, 2)})
    canonical = {}
    schedules = {k: dict(activation_bits_by_call=v, canonical_id=canonical.setdefault(tuple(v), k))
                 for k, v in policies.items()}
    per_case = [dict(r, **{name: values[i//120, i%120] for name, values in raw.items()})
                for i, r in enumerate(records)]
    return per_case, calls, bins, stability, details, schedules


def run(args):
    records, ids, c12, prev, provenance = inputs(args)
    per_case, calls, bins, stability, details, schedules = analyze(records, ids, c12, prev["normalized_epsilon"])
    dest = args.out
    dest.mkdir()
    for name, rows in (("per_case", per_case), ("sensitivity", calls), ("bins", bins), ("stability", stability)):
        table(dest/(name+".csv"), rows)
    write_json(dest/"summary.json", details)
    write_json(dest/"policies.json", dict(scale_sha256=provenance["frozen_scale"], budget=12,
               binning=prev["binning"], schedules=schedules))
    write_json(dest/"manifest.json", dict(experiment="M4-1 S2", split="train", exams=3, observations=360,
               trajectory="W4-ref FP32 activations", methods=dict(coarse=MSE, refine=BASE), provenance=provenance,
               score_order="per exam then mean", tie="earlier call index", sigma_tie=prev["tie_break"],
               normalized_epsilon=0., files={p.name: sha(p) for p in dest.iterdir()}))
    print(details)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "frozen", "sigma", "trial", "profile", "prepared", "previous", "protocol", "manifest", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    run(parser.parse_args())
