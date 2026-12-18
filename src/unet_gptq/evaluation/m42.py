"""Freeze the reported M4-1 policy after checking its train log, then compare v2 scores."""
import argparse
import csv
import sys
from pathlib import Path
from statistics import fmean

import numpy as np
import yaml

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from unet_gptq.evaluation import m4_plan
from unet_gptq.evaluation.m4_plan import SEEDS, calls, trace
from unet_gptq.evaluation.paired import check, inputs, load, read_csv, sha, table, write_json

RANKED = (55, 58, 71, 59, 54, 46, 53, 51, 76, 72, 60, 63)  # one based
TOP = frozenset(i - 1 for i in RANKED)
RULE = "M4-1.W4-ref.squared-L2.coarse12"


C12 = tuple(sorted(RANKED))
CONTROLS = tuple(f"R12_{seed}" for seed in SEEDS)
PREVIEW = Path(__file__).with_name("preview.csv")
PROTOCOL = Path(__file__).resolve().parents[3] / "configs/brain-coarse-refine.yaml"


def measure(rows, sources, hashes):
    check(len(sources) == len(set(sources)) == 3 and len(rows) == 360, "expected 3 x 120 rows")
    grid = calls()
    errors = np.full((3, 120, 2), np.nan)
    for row in rows:
        check(row["source_sha256"] in sources and row["trajectory"] == "W4-ref"
              and row["metric"] == "squared_l2" and all(row[k] == v for k,v in hashes.items()),
              "mismatched profile provenance")
        i = sources.index(row["source_sha256"])
        j = int(row["call1"]) - 1
        check(0 <= j < 120 and (row["stage"], int(row["t"])) == (grid[j]["stage"], grid[j]["t"]),
              "wrong stage, time or call number")
        check(np.isnan(errors[i, j]).all(), "duplicate measurement")
        errors[i,j] = float(row["E4"]), float(row["E8"])
        check(np.isfinite(errors[i,j]).all() and (errors[i,j] >= 0).all(), "invalid error")
    gain = errors[:, :, 0] - errors[:, :, 1]
    means = [fmean(column) for column in gain.T]
    order = sorted(range(120), key=lambda j: (-means[j], j))
    check(means[order[11]] > means[order[12]], "tie at cutoff, check unrounded input")
    check(frozenset(order[:12]) == TOP, "train Top-12 differs from the reported frozen set")
    pos = sum(max(x, 0) for x in means)
    check(pos > 0, "undefined positive gain")
    hit = sum(max(means[i], 0) for i in TOP)
    rand = .12 * sum(max(x, 0) for x in means[:100])
    audit = dict(n_train=3, n_calls=360, ranked_call1=[i+1 for i in order[:12]],
                 same_rank_order=[i+1 for i in order[:12]] == list(RANKED),
                 min_coarse=min(means[:100]), max_refine=max(means[100:]),
                 rank12_minus_rank13=means[order[11]]-means[order[12]],
                 negative_refine_t=[grid[i]["t"] for i in range(100,120) if means[i] < 0],
                 top12_positive_share_pct=100*hit/pos, expected_random_coarse_pct=100*rand/pos,
                 share_gap_pp=100*(hit-rand)/pos, top_sum=sum(means[i] for i in TOP),
                 random_expected=.12*sum(means[:100]), positive_sum=pos,
                 stage_gap=min(means[:100])-max(means[100:]), shared_scale_cases=True,
                 saturation=None, per_call_input_range=None, a4_trajectory_squared_l2=None)
    audit["relative_gain_pct"] = 100*(audit["top_sum"]/audit["random_expected"]-1) if audit["random_expected"] else None
    ranked, folds, tail = [], [], []
    cumulative = 0.
    for rank, j in enumerate(order, 1):
        cumulative += max(means[j], 0)
        ranked.append(dict(**grid[j], rank=rank, S=means[j], mean_E4=fmean(errors[:,j,0]),
                           mean_E8=fmean(errors[:,j,1]), cumulative_positive_pct=100*cumulative/pos))
    for i, held in enumerate(gain):
        selected = np.argsort(-np.delete(gain, i, axis=0).mean(0), kind="stable")[:12]
        baseline = 12 * held[:100].mean()
        selected_sum = held[selected].sum()
        folds.append(dict(case=i+1, coarse_min=held[:100].min(), refine_max=held[100:].max(),
                          stage_gap=held[:100].min()-held[100:].max(),
                          selected_call1=" ".join(map(str, sorted(selected+1))),
                          overlap_C12=len(TOP.intersection(selected)),
                          selected_sum=selected_sum, random_expected=baseline,
                          gain_pct=100*(selected_sum/baseline-1) if baseline else None))
        for j in range(112, 120):
            tail.append(dict(case=i+1, **grid[j], E4=errors[i,j,0], E8=errors[i,j,1], S=held[j]))
    return ranked, folds, tail, audit


def verify_profile(path, volumes, weight_hash, calibration_hash, *, sources=None, details=False):
    train = {v["sha256"]:v for v in volumes if v["split"] == "train"}
    other = [v for v in volumes if v["split"] != "train"]
    rows = read_csv(path)
    if sources is None:
        sources = list(dict.fromkeys(r["source_sha256"] for r in rows))
    check(set(sources) <= train.keys(), "profile outside train")
    groups = {train[s]["group_id"] for s in sources}
    check(len(groups) == 3 and groups.isdisjoint(v["group_id"] for v in other)
          and set(sources).isdisjoint(v["sha256"] for v in other), "duplicate exam or split overlap")
    hashes = dict(w4_sha256=weight_hash, activation_calibration_sha256=calibration_hash)
    ranked, folds, tail, audit = measure(rows, sources, hashes)
    return (audit, ranked, folds, tail) if details else (audit, ranked)


def build_bits():
    def bits(selected):
        return [8 if i in selected else 4 for i in range(120)]
    out = {"B0":bits([]), "C12":bits(TOP)}
    for seed in SEEDS:
        rng = np.random.Generator(np.random.PCG64(seed))
        out[f"R12_{seed}"] = bits(set(rng.choice(100,12,replace=False)))
    return out


def verify_preview(policies, path):
    locations = [dict(policy=name, **c) for name, bits in policies.items()
                 for c in calls() if bits[c["call0"]] == 8]
    expected = [{k:str(v) for k,v in r.items()} for r in locations]
    check(read_csv(path) == expected, "preview.csv does not match policy, call order, stage or timestep")
    return locations


def verify_plan(plan):
    bits = plan["activation_bits_by_call"]
    check(plan.get("rule") == RULE and plan["calls"] == calls()
          and plan["seeds"] == list(SEEDS) and bits == build_bits(), "M4-2 policy mismatch")
    check(plan.get("preview_sha256") == sha(PREVIEW), "different preview.csv")
    verify_preview(bits, PREVIEW)
    if "legacy_B1" in plan:
        legacy = plan["legacy_B1"]
        check(plan.get("previous_policy_sha256") and len(legacy) == 120
              and legacy[:100].count(8) == 7 and legacy[:100].count(4) == 93
              and legacy[100:] == [8] * 5 + [4] * 15, "invalid legacy B1")
    p = plan["protocol"]
    check((p["seed"], p["split"], p["sampler"], p["coarse_samples"], p["sense_step"])
          == (1, "val", "coarse_refine", 1, .8), "unexpected protocol")
    return bits


def check_selection(args, meta, data, ranked):
    # The older plan supplies provenance and legacy B1 only. B3 has a different RNG stream.
    old = m4_plan.build_plan(args, meta)
    selection = load(args.selection)
    check(selection["protocol"] == data["protocol"] and selection["trajectory"] == "W4-ref FP32 activations"
          and selection["integer_bounds"] == {"4": [-8, 7], "8": [-128, 127]}, "profile mismatch")
    saved = read_csv(args.selection.with_name("sensitivity.csv"))
    for r in ranked:
        s = saved[r["call0"]]
        check(r["rank"] == int(s["rank"]) and all(
            np.isclose(r[k], float(s[field]), rtol=1e-13, atol=0)
            for k, field in (("S","S_j"), ("mean_E4","mean_E4"), ("mean_E8","mean_E8"))),
            "different M4-1 scores or ranks")
    data.update({k:old[k] for k in ("selection_sha256", "sensitivity_sha256", "previous_policy_sha256")})
    if args.previous_policy:
        data["legacy_B1"] = old["activation_bits_by_call"]["B4"]
    if args.previous_plan:
        previous = load(args.previous_plan)
        check(all(previous[k] == old[k] for k in old if k != "numpy"), "different archived plan")
        data["previous_plan_sha256"] = sha(args.previous_plan)


def plan(a):
    m = trace(a.w4_npz, a.manifest)
    h = sha(a.calibration)
    cal = load(a.calibration)
    protocol_path = getattr(a, "protocol", PROTOCOL)
    protocol = yaml.safe_load(protocol_path.read_text())
    check(m["checkpoint_sha256"] == sha(a.weights) == cal["w4_sha256"]
          and cal["manifest_sha256"] == sha(a.manifest)
          and protocol["selected_fp_sha256"] == m["source_fp_sha256"], "different W4, FP or M0")
    check(cal["sites"] == len(cal["scales"]) == 55 and cal["zero_point"] == 0
          and cal["method"] == "static per-layer absmax", "unexpected activation calibration")
    scales = []
    for name, values in cal["scales"].items():
        x, y = values["4"], values["8"]
        check(0 < x < np.inf and 0 < y < np.inf and
              (np.isclose(7*x, 127*y, rtol=1e-12, atol=0) or x == y == 1), "invalid scales")
        scales.append(dict(layer=name, A4=x, A8=y, zero_point=0))
    volumes = load(a.manifest)["volumes"]
    train = [v for v in volumes if v["split"] == "train"]
    sources = [c["source_sha256"] for c in cal["cases"]]
    check([c["train_index"] for c in cal["cases"]] == protocol["calibration_records"]
          and all(0 <= c["train_index"] < len(train) and c["slice_index"] == protocol["slice_index"]
                  and train[c["train_index"]]["sha256"] == c["source_sha256"] for c in cal["cases"]),
          "train calibration mismatch")
    audit, ranked, folds, tail = verify_profile(a.profile, volumes, m["checkpoint_sha256"], h,
                                                sources=sources, details=True)
    check(audit["same_rank_order"] and audit["stage_gap"] > 0
          and audit["negative_refine_t"] == list(range(14, -1, -2)), "M4-1 report mismatch")
    policies = build_bits()
    data = dict(rule=RULE, seeds=list(SEEDS), numpy=np.__version__, calls=calls(),
                rng="PCG64(seed), choice(100, 12, replace=False)", preview_sha256=sha(PREVIEW),
                protocol=protocol, protocol_sha256=sha(protocol_path),
                manifest_sha256=sha(a.manifest), trace_npz_sha256=sha(a.w4_npz),
                w4_sha256=m["checkpoint_sha256"], activation_calibration_sha256=h,
                profile_sha256=sha(a.profile), activation_bits_by_call=policies)
    if getattr(a, "selection", None):
        check_selection(a, m, data, ranked)
    else:
        check(not getattr(a, "previous_plan", None) and not getattr(a, "previous_policy", None),
              "missing M4-1 policy")
    if getattr(a, "cases", None):
        data["cases_sha256"] = sha(a.cases)
    verify_plan(data)
    locations = verify_preview(policies, PREVIEW)
    audit.update(inputs={k:v for k,v in data.items() if k.endswith("_sha256")},
                 preview_rows=len(locations), preview_matches=True,
                 legacy_overlap=sum(data["legacy_B1"][i] == 8 for i in TOP) if "legacy_B1" in data else None,
                 controls={name:sum(policies[name][i] == 8 for i in TOP) for name in CONTROLS})
    a.out.mkdir(exist_ok=False, parents=True)
    write_json(a.out/"audit.json", audit)
    with (a.out/"locations.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(locations[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(locations)
    for file, rows in (("ranked", ranked), ("leave_one_out", folds),
                       ("last_eight", tail), ("scales", scales)):
        table(a.out/(file+".csv"), rows)
    write_json(a.out/"policies.json", data)
    print(f"Verified 360 measurements and {len(locations)} preview rows. M4-2 plan frozen.")


def compare(a):
    from unet_gptq.evaluation.m42_compare import compare as compare_scores
    compare_scores(a)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(required=True)
    make = subs.add_parser("plan")
    for key in ("manifest","w4-npz","weights","profile","calibration","out"):
        make.add_argument("--"+key, type=Path, required=True)
    make.add_argument("--protocol", type=Path, default=PROTOCOL)
    for key in ("selection", "previous-policy", "previous-plan", "cases"):
        make.add_argument("--" + key, type=Path)
    make.set_defaults(run=plan, sensitivity=None)
    score = subs.add_parser("compare")
    inputs(score)
    score.add_argument("--plan", type=Path, required=True)
    score.add_argument("--scores", type=Path, required=True)
    score.set_defaults(run=compare)
    a = cli.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
