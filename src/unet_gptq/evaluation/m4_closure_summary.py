"""Verify balanced fixed-scale measurements. All paired estimates use four exams."""
import json
from pathlib import Path
from statistics import fmean, median

import numpy as np

from .paired import check, load, read_csv, sha, table, write_json

QUALITY = ("magnitude_nmse", "complex_nmse", "sampled_kspace_relative")
COST = ("seconds", "peak_mib", "peak_reserved_mib")
METRICS = QUALITY+COST
FAMILIES = ("B2_all", "B2_coarse")
PAIRS = (("legacy_B1","B2_all"), ("M4_top12","B2_coarse"), ("M4_top12","B2_all"),
         ("M4_top12","legacy_B1"), ("M4_top12","B0"), ("legacy_B1","B0"), ("B2_all","B2_coarse"))


def summarize(rows, plan, backend):
    arms = plan["arms"]
    check(len(rows) == 156 and len(arms) == 13 and len(plan["cases"]) == 4, "wrong coverage")
    groups = {}
    for row in rows:
        i, name, repeat = int(row["position"]), row["policy"], int(row["repeat"])
        check(0 <= i < 4 and name in arms and repeat in range(1,4)
              and row["backend"] == backend and int(row["a8_calls"]) == arms[name].count(8)
              and all(row[k] == plan["cases"][i][k] for k in ("mask_sha256","noise_sha256"))
              and all(np.isfinite(float(row[k])) and float(row[k]) >= 0 for k in METRICS),
              "wrong backend, policy, pair or metric")
        group = groups.setdefault((name,i), {})
        check(repeat not in group, "duplicate observation")
        group[repeat] = row
    exams, summary, pairs = [], [], []
    for (name,i), group in groups.items():
        check(len(group) == 3, "missing repeat")
        data = list(group.values())
        result = dict(policy=name, position=i, identical_outputs=len({
            (r["image_sha256"],r["coarse_sha256"]) for r in data}) == 1)
        for k in METRICS:
            v = [float(r[k]) for r in data]
            result[k] = (fmean if k in QUALITY else median if k == "seconds" else max)(v)
            result[k+"_range"] = max(v)-min(v)
        exams.append(result)
    for family in FAMILIES:
        for i in range(4):
            seeds = [r for r in exams if r["position"] == i and r["policy"].startswith(family+"_")]
            check(len(seeds) == 5, "missing random arm")
            exams.append(dict(policy=family, position=i,
                         **{k:fmean(r[k] for r in seeds) for k in METRICS}))
    by_name = {}
    for name in [*arms, *FAMILIES]:
        group = sorted((r for r in exams if r["policy"] == name), key=lambda r:r["position"])
        check(len(group) == 4, "missing exam")
        by_name[name] = {k: np.array([r[k] for r in group]) for k in METRICS}
        summary.append(dict(policy=name, **{k:float(max(v) if k.startswith("peak") else v.mean())
                                            for k,v in by_name[name].items()}))
    for family in FAMILIES:
        target = next(r for r in summary if r["policy"] == family)
        seeds = [r for r in summary if r["policy"].startswith(family+"_")]
        target.update(seed_nmse_min=min(r["magnitude_nmse"] for r in seeds),
                      seed_nmse_max=max(r["magnitude_nmse"] for r in seeds))
    indices = np.random.default_rng(1).integers(0, 4, (10000,4))
    for a,b in PAIRS:
        for k in METRICS:
            v = by_name[a][k]-by_name[b][k]
            lo, hi = np.percentile(v[indices].mean(1), [2.5,97.5])
            pairs.append(dict(a=a,b=b,metric=k,delta=float(v.mean()),lo=lo,hi=hi,
                              lower=int((v<0).sum()),equal=int((v==0).sum()),higher=int((v>0).sum())))
    return dict(backend=backend, per_exam=exams, policies=summary, contrasts=pairs,
                repeated_outputs_identical=all(r.get("identical_outputs",True) for r in exams),
                peak="policy maximum; family max across exams of seed means; delta uses exam peaks",
                seconds="per-exam median of 3; mean over seeds then exams")


def crosscheck(args, plan, backend, result):
    legacy = args.previous.parent if backend=="fake" else args.runs/"integer-b0-b1-20261211"
    policy = load(legacy/"policy.json")
    check(all(policy[k] == args.policy[k] for k in ("w4_sha256","scales","stage_t","integer_bounds",
          "zero_point","manifest_sha256","protocol")), "legacy mismatch")
    rows = read_csv(legacy/"measurements.csv")
    check(len(rows)==24,"incomplete old benchmark")
    deltas = []
    for i, c in enumerate(plan["cases"]):
        for name, old in (("B0","B0"), ("legacy_B1","B1")):
            matched = [r for r in rows if r["policy"]==old and int(r["record"])==c["record_index"]
                       and int(r["slice_index"])==c["slice_index"]]
            check(len(matched)==3 and all(r[k]==c[k] for r in matched for k in ("mask_sha256","noise_sha256")),
                  "unpaired old results")
            new = next(r for r in result["per_exam"] if r["position"]==i and r["policy"]==name)
            deltas.append({k:new[k]-fmean(float(r[k]) for r in matched) for k in QUALITY})
    return {k:max(abs(d[k]) for d in deltas) for k in QUALITY}


def check_overlap(args, plan):
    cases = load(args.prepared/"cases.json")
    old = args.runs/"m4-2-sigma-20261222/recon"
    arms = load(old/"arms.json")
    aliases = {"B0":"B0", "legacy_B1":"B1", "M4_top12":"C12",
               **{f"B2_coarse_{s}":f"R12_{s}" for s in plan["seeds"]}}
    replay = {(r["index"],r["policy"]): r for r in map(json.loads,(old/"replay.jsonl").read_text().splitlines())}
    measured = read_csv(args.out/"measure-fake/measurements.csv")
    count = matched = 0
    for i, c in enumerate(plan["cases"]):
        for j,case in enumerate(cases):
            if (case["record_index"],case["slice_index"]) != (c["record_index"],c["slice_index"]):
                continue
            check(all(case[k] == c[k] for k in ("mask_sha256","noise_sha256","source_sha256")), "overlap mismatch")
            for name,alias in aliases.items():
                r = replay[j,alias]
                check(arms[alias] == plan["arms"][name] == r["bits"] and r["replay"]
                      and sha(old/alias/f"{j}.npz") == r["sha256"], "wrong M4-2 replay")
                count += 1
                matched += int(all(row["image_sha256"]==r["refined"] and row["coarse_sha256"]==r["coarse"]
                                   for row in measured if int(row["position"])==i and row["policy"]==name))
    check(count==16, "wrong pilot overlap")
    return dict(eligible=count, identical=matched)


def finish(args, plan):
    root = args.out
    checks = {}
    for backend in ("fake","integer"):
        folder = root/("measure-"+backend)
        data = summarize(read_csv(folder/"measurements.csv"),plan,backend)
        data["environment"] = load(folder/"environment.json")
        data["old_max_abs_delta"] = crosscheck(args,plan,backend,data)
        checks[backend] = dict(rows=156, repeated_identical=data["repeated_outputs_identical"],
                               old_max_abs_delta=data["old_max_abs_delta"])
        if backend=="integer":
            parity = load(folder/"parity.json")
            check(len(parity)==55 and all(set(v)=={"4","8"} for v in parity.values()), "missing parity")
            checks[backend]["max_layer_error"] = max(max(v.values()) for v in parity.values())
        write_json(folder/"summary.json",data)
        with (folder/"summary.jsonl").open("x") as f:
            for key in ("per_exam","policies","contrasts"):
                for r in data[key]:
                    f.write(json.dumps(dict(kind=key,**r),allow_nan=False)+"\n")
        table(folder/"paired.csv",data["contrasts"])
    checks["M42"] = check_overlap(args,plan)
    write_json(root/"closure_status.json",dict(completed=True, replay_gate=True, checks=checks,
               summary_code=sha(Path(__file__)), files={str(f.relative_to(root)):sha(f)
                       for f in root.rglob("*") if f.is_file() and f.suffix in (".csv",".json",".jsonl")}))
    print(checks)
