"""CPU endpoint comparisons on the frozen W4-pass subset. Keep all rows local."""
import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path

import numpy as np

from .. import roi_eval
from ..paired import check, load, read_csv, sha, table, write_json
from . import validation as v
from .coarse12 import NEW, OLD
from .coarse12_stats import roi_key
from .failure_timing import SOURCE, timing, transition

CANDIDATES = (NEW, OLD, "S2-B0", "S2-C12-L2", "S2-C12-Norm")
METRICS = ("roi_nmse", "roi_ssim", "hf_nmse", "gradient_nmse")


def indexed(rows):
    data = {roi_key(r): r for r in rows}
    check(len(data) == len(rows), "duplicate ROI")
    return data


def paired_counts(before, after):
    check(before.keys() == after.keys(), "different ROI sets")
    counts = Counter(transition(before[k], after[k]) for k in before)
    result = {k: counts[k] for k in ("pass", "new", "recovered", "persistent")}
    check(sum(result.values()) == len(before)
          and result["persistent"] + result["recovered"] == sum(before.values())
          and result["persistent"] + result["new"] == sum(after.values()), "wrong transitions")
    return result


def verify_events(root, fixed):
    failures = {k for k, r in fixed.items() if float(r["refined_roi_nmse"]) > float(r["zf_roi_nmse"])}
    events = indexed(read_csv(root/"events.csv"))
    series = defaultdict(list)
    for r in read_csv(root/"post_dc.csv"):
        series[roi_key(r)].append(r)
    check(len(failures) == 12 and failures == events.keys() == series.keys()
          == indexed(read_csv(root/"source_failures.csv")).keys(), "different source failures")
    for key, rows in series.items():
        z = float(fixed[key]["zf_roi_nmse"])
        values = [float(r["roi_nmse"]) for r in rows]
        check(values[0] == float(fixed[key]["coarse_roi_nmse"])
              and values[-1] == float(fixed[key]["refined_roi_nmse"]), "wrong replay endpoints")
        for row, spec in zip(rows, v.m4_plan.calls()[99:], strict=True):
            check(all(row[k] == str(x) for k, x in spec.items()) and float(row["zf"]) == z
                  and row["failed"] == str(float(row["roi_nmse"]) > z), "wrong post-DC state")
        check(all(events[key][k] == ("" if x is None else str(x)) for k, x in timing(values,z).items()),
              "different events")


def endpoints(co, root, prepared, fixed):
    old = co.parent/"m4-2-s2-20261224"
    prior, plan, source = (load(p/"plan.json") for p in (old, co, root))
    previous = old/"results-with-legacy/roi.csv"
    check(sha(old/"plan.json") == source["prior"] == plan["original_plan"]
          and source["scale"] == plan["scales"] and sha(previous) == source["roi"]
          and sha(prepared/"cases.json") == plan["cases"] == prior["cases"], "unpaired inputs")
    cases = [c for c in load(prepared/"cases.json") if c["cohort"] == "additional"]
    baseline = read_csv(previous)
    paired = read_csv(co/"results/roi_paired.csv")
    final = {n: indexed([r for r in baseline if r["policy"] == n]) for n in CANDIDATES if n != NEW}
    final[NEW] = indexed([r for r in paired if r["policy"] == NEW and r["stage"] == "refined"])
    positions = sorted({int(r["position"]) for r in fixed.values()})
    check(len(positions) == 65, "different slice subset")
    rows = []
    for i in positions:
        c = cases[i]
        ref = np.load(co/str(i)/"ref.npy", allow_pickle=False)
        check(v.runner.digest(ref) == c["reference_sha256"] and sha(Path(c["w4_npz"])) == c["w4_npz_sha256"],
              "changed reference")
        _, mask, meta, zf = roi_eval.load_npz(c["w4_npz"], raw_zf=True)
        v.check_reference(meta,c,prior)
        check(v.runner.digest(mask) == c["mask_sha256"], "wrong mask")
        masks = roi_eval.roi_masks(c, ref.shape, ref.shape)
        observed = None
        for n in (SOURCE, *CANDIDATES):
            path, config = (co, plan) if n == NEW else (old, prior)
            with np.load(path/str(i)/(n+".npz"), allow_pickle=False) as archive:
                proof = v.verify_output(archive, n, meta, c, config, zf, observed)
                observed = proof["observed"]
                if n == SOURCE:
                    continue
                images = {s: np.abs(archive[s]).astype(float) for s in ("coarse","refined")}
            _, maps = roi_eval.ssim_maps(ref,images)
            for j, roi, m, clipped in masks:
                key = c["group"], c["slice_index"], j
                if key not in fixed:
                    continue
                src = fixed[key]
                check(not clipped and int(src["position"]) == i and roi["label"] == src["label"]
                      and m.sum() == roi["pixels"] == int(src["pixels"]), "different ROI")
                row = {k: val for k, val in src.items() if not k.startswith(("coarse_", "refined_"))}
                row["policy"] = n
                for stage, img in images.items():
                    scores = roi_eval.metrics(img,ref,m,np.zeros_like(m),score_map=maps[stage])
                    for metric in METRICS:
                        x = scores[metric]
                        check((x is None and metric != "roi_nmse") or (x is not None and np.isfinite(x)),
                              "invalid score")
                        row[stage+"_"+metric] = x
                check(all(row["refined_"+k] == float(final[n][key][k]) for k in ("roi_nmse","roi_ssim")),
                      "different final score")
                z, f = float(src["zf_roi_nmse"]), row["refined_roi_nmse"]
                row.update(policy_minus_w4=f-float(src["w4_roi_nmse"]), policy_minus_zf=f-z,
                           stage_transition=transition(row["coarse_roi_nmse"] > z, f > z))
                rows.append(row)
    return rows


def summarize(fixed, rows):
    statuses, strata = {}, []
    for n in (SOURCE, *CANDIDATES):
        group = fixed if n == SOURCE else indexed([r for r in rows if r["policy"] == n])
        check(group.keys() == fixed.keys(), "incomplete endpoint scores")
        status = {k: float(r["refined_roi_nmse"]) > float(r["zf_roi_nmse"]) for k,r in group.items()}
        statuses[n] = status
        for field in ("label", "size", "exam", "omit_exam", "all"):
            groups = defaultdict(list)
            for k,r in group.items():
                if field == "omit_exam":
                    for e in sorted({x[0] for x in group} - {k[0]}):
                        groups[e].append(k)
                else:
                    groups[r[field] if field != "all" else "all"].append(k)
            for label, keys in sorted(groups.items()):
                count = sum(status[k] for k in keys)
                valid = {s+"_"+m+"_n":sum(group[k][s+"_"+m] not in (None,"") for k in keys)
                         for s in ("coarse","refined") for m in METRICS}
                strata.append(dict(policy=n, field=field, value=label, rois=len(keys),
                                   exams=len({k[0] for k in keys}), failures=count, rate=count/len(keys), **valid))
    comparisons = [(SOURCE,n) for n in CANDIDATES] + [(OLD,NEW)]
    changes = [dict(before=a, after=b, **paired_counts(statuses[a],statuses[b])) for a,b in comparisons]
    return changes, strata


def main(co, root, prepared):
    for folder, name in ((root,"verified.json"), (co/"results","verification.json")):
        proof = load(folder/name)
        check(all(sha(folder/f) == h for f,h in proof["files"].items()), "changed input table")
    check(proof["plan"] == sha(co/"plan.json"), "changed comparison plan")
    fixed = indexed(read_csv(root/"roi_146.csv"))
    check(len(fixed) == 146 and len({k[0] for k in fixed}) == 9
          and all(float(r["w4_roi_nmse"]) <= float(r["zf_roi_nmse"]) for r in fixed.values()), "bad population")
    verify_events(root, fixed)
    rows = endpoints(co,root,prepared,fixed)
    changes, strata = summarize(fixed,rows)
    files = {"candidate_endpoints.csv": rows, "policy_transitions.csv": changes, "strata.csv": strata}
    for name, data in files.items():
        table(root/name,data)
    write_json(root/"endpoint_verification.json", dict(source=sha(root/"verified.json"),
               comparison=sha(co/"results/verification.json"), code=sha(Path(__file__)),
               files={k:sha(root/k) for k in files}))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("coarse", "timing", "prepared"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    main(args.coarse,args.timing,args.prepared)
