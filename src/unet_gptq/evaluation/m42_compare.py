"""Paired, exam-weighted M4-2 contrasts conditional on five frozen control lists."""
from collections import defaultdict
from statistics import fmean

import numpy as np

from unet_gptq.evaluation import paired
from unet_gptq.evaluation.m4_compare import seed_mean
from unet_gptq.evaluation.m42 import CONTROLS, verify_plan
from unet_gptq.evaluation.paired import check, load, sha, table, write_json


def bootstrap(values):
    if len(values) < 2:
        return None, None
    sampled = np.random.default_rng(1).choice(values, (10000, len(values)), replace=True)
    return np.percentile(sampled.mean(1), [2.5, 97.5])


def collect(folder, target, plan, files):
    policies = verify_plan(plan).copy()
    if (folder/"B1").exists():
        check("legacy_B1" in plan, "unverified B1")
        policies["B1"] = plan["legacy_B1"]
    arms = {}
    for name in policies:
        if name == "B0":
            continue
        root = folder/name
        data = paired.scores(root, target, dict(plan, activation_bits_by_call=policies), name)
        baseline = {k:{f:v for f,v in r.items() if f != "right"} for k,r in data.items()}
        if not arms:
            common = baseline
            arms["B0"] = {k:r["left"] for k,r in data.items()}
        check(common == baseline, "different B0, ZF, sampling conditions or ROI")
        arms[name] = {k:r["right"] for k,r in data.items()}
        files.extend([root/"paired.csv", root/"slice_metrics.csv"])
    arms["mean_R12"] = seed_mean([arms[name] for name in CONTROLS])
    for key,r in common.items():
        metric = "roi_nmse" if r["level"] == "roi" else "magnitude_nmse"
        check(r.get("clipped") != "True" and r["zf"][metric] is not None
              and all(arm[key][metric] is not None for arm in arms.values()), "invalid primary score")
        case = target[key[:2]]
        if r["level"] == "slice" and case.get("noise"):
            check(r["noise_sha256"] == case["noise"], "different M3 noise")
    return arms, common


def summarize(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        cohorts = [row["cohort"], "combined"]
        if row["cohort"].startswith("pilot"):
            cohorts.append("pilot_all")
        for cohort in cohorts:
            for field, value in row.items():
                if field.startswith("delta_"):
                    key = (row["comparison"], cohort, field[6:])
                    groups[key][row["exam"]].append(value)
    exams, summary = [], []
    for (comparison, cohort, metric), items in groups.items():
        identity = dict(comparison=comparison, cohort=cohort, metric=metric, label="*", size="*")
        means = []
        count = 0
        for exam, values in sorted(items.items()):
            valid = [v for v in values if v is not None]
            mean = fmean(valid) if valid else None
            if valid:
                means.append(mean)
            count += len(valid)
            exams.append(dict(**identity, exam=exam, n=len(values), defined=len(valid), delta=mean))
        lo, hi = bootstrap(means)
        summary.append(dict(**identity, n_exams=len(means), eligible_exams=len(items),
                            n=sum(map(len, items.values())), defined=count,
                            mean=fmean(means) if means else None, ci_low=lo, ci_high=hi))
    return exams, summary


def compare(args):
    plan = load(args.plan)
    if "cases_sha256" in plan:
        check(sha(args.cases) == plan["cases_sha256"], "frozen cases changed")
    if "protocol_sha256" in plan:
        check(sha(args.protocol) == plan["protocol_sha256"], "frozen protocol changed")
    target = paired.source(args, plan)
    volumes = [v for v in load(args.manifest)["volumes"] if v["split"] == "val"]
    pilot = {volumes[i]["group_id"] for i in plan["protocol"]["evaluation_records"]}
    for c in load(args.cases):
        key = c["source_sha256"], c["slice_index"]
        cohort = ("pilot8" if key[1] == plan["protocol"]["slice_index"] else "pilot_other") \
            if target[key]["group"] in pilot else "additional"
        check(c.get("cohort", cohort) == cohort and c["rois"], "incorrect cohort or empty ROI")
        target[key].update(cohort=cohort, noise=c.get("noise_sha256"))
    files = [args.manifest, args.cases, args.protocol, args.plan]
    arms, common = collect(args.scores, target, plan, files)
    contrasts = [("C12", "mean_R12"), ("C12", "B0"), ("mean_R12", "B0")]
    for name in CONTROLS:
        contrasts.extend([("C12", name), (name, "B0")])
    if "B1" in arms:
        contrasts.append(("C12", "B1"))
    boxes, slices, failures = [], [], []
    for key, row in common.items():
        roi = row["level"] == "roi"
        base = dict(exam=row["exam"], slice=row["slice"], roi=row["roi"],
                    cohort=target[key[:2]]["cohort"], label=row.get("label"), size=row.get("size"))
        if roi:
            zf = row["zf"]["roi_nmse"]
            flags = {name:data[key]["roi_nmse"] > zf for name,data in arms.items()}
            failures.append(dict(**base, **flags, R12_seed_failures=sum(flags[n] for n in CONTROLS)))
        for a,b in contrasts:
            result = dict(**base, comparison=a+"_minus_"+b)
            for metric, x in arms[a][key].items():
                y = arms[b][key][metric]
                result["candidate_"+metric] = x
                result["baseline_"+metric] = y
                result["zf_"+metric] = row["zf"][metric]
                result["delta_"+metric] = x-y if None not in (x,y) else None
            (boxes if roi else slices).append(result)
    exams, summary = summarize(boxes+slices)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("summary",summary), ("exams",exams), ("boxes",boxes),
                       ("slices",slices), ("failures",failures)):
        table(args.out/(name+".csv"), rows)
    write_json(args.out/"inputs.json", {str(f):sha(f) for f in files})
