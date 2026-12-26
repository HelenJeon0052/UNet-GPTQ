"""Coarse and final paired measures for the fixed Coarse-only S2 comparison."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from .. import m42_compare, roi_eval
from ..paired import check, load, read_csv, sha, table, write_json
from . import validation as v
from .coarse12 import NEW, OLD, RANDOM
from .validation_stats import measure


def roi_key(r):
    return r["exam"], int(r["slice"]), int(r["roi"])


def collect(args, plan, cases):
    prior = load(args.reuse/"plan.json")
    scores = args.reuse/"results-with-legacy"
    verification = load(scores/"verification.json")
    check(sha(scores/"roi.csv")==verification["files"]["roi.csv"] and
          verification["plan"]==plan["original_plan"], "old scores changed")
    earlier = read_csv(scores/"roi.csv")
    past = {(r["policy"],roi_key(r)):r for r in earlier}
    check(len(earlier)==len(past), "duplicate previous score")
    selected = {roi_key(r) for r in read_csv(args.root/"audit/frozen_keys.csv")}
    rois, global_scores, replay = [], [], []
    policies = [NEW, *plan["reuse"]]
    for i,case in enumerate(cases):
        root = args.out/str(i)
        ref = np.load(root/"ref.npy",allow_pickle=False)
        check(v.runner.digest(ref)==case["reference_sha256"],"wrong reference")
        with np.load(case["w4_npz"], allow_pickle=False) as z:
            meta = json.loads(z["metadata"].item())
            zf = z["zero_filled"]
            check(v.runner.digest(z["mask"])==case["mask_sha256"], "changed mask")
        v.check_reference(meta,case,plan)
        masks = roi_eval.roi_masks(case,ref.shape,ref.shape)
        images = {s:{"ZF":np.abs(zf).astype(float)} for s in ("coarse","refined")}
        observed = None
        for name in policies:
            p = (args.out if name==NEW else args.reuse)/str(i)/(name+".npz")
            with np.load(p,allow_pickle=False) as z:
                proof = v.verify_output(z,name,meta,case,plan if name==NEW else prior,zf,observed)
                check(i!=0 or proof["full_repeat"], "missing full repeat")
                check(name!=NEW or proof["shared_prefix"]==0, "unexpected prefix reuse")
                observed = proof["observed"]
                for stage,d in images.items():
                    d[name] = np.abs(z[stage]).astype(float)
                replay.append(dict(index=i,policy=name,reused=name!=NEW,sha256=sha(p),observed=observed,
                                   coarse=proof["images"]["coarse"],refined=proof["images"]["refined"],
                                   mask=proof["mask"],noise=proof["noise"],bits=proof["bits"],
                                   scale=proof["scale"],sites=proof["sites"],full_repeat=proof["full_repeat"]))
        for stage,grid in images.items():
            ident = dict(stage=stage,exam=case["group"],slice=case["slice_index"])
            g = {k:float(np.sum((x-ref)**2)/np.sum(ref**2)) for k,x in grid.items()}
            g[RANDOM] = fmean(g[n] for n in plan["controls"])
            for name in (*policies,RANDOM):
                global_scores.append(dict(**ident,policy=name,global_nmse=g[name]))
            for j,values in measure(ref,grid,masks):
                k = case["group"],case["slice_index"],j
                z = values.pop("ZF")["roi_nmse"]
                w4 = float(past["Reference",k]["roi_nmse"])
                check(z==float(past["ZF",k]["roi_nmse"]) and (k in selected)==(w4<=z),"changed denominator")
                for n,d in values.items():
                    if n!=NEW and stage=="refined":
                        check(all(float(past[n,k][m])==y for m,y in d.items()),"old ROI mismatch")
                    d.update(failed=int(d["roi_nmse"]>z),excess=d["roi_nmse"]-z)
                values[RANDOM] = {m:fmean(values[n][m] for n in plan["controls"]) for m in values[NEW]}
                for name,d in values.items():
                    rois.append(dict(**ident,roi=j,frozen=k in selected,policy=name,zf_roi_nmse=z,**d))
    return rois, global_scores, replay


def aggregate(plan,rois,global_scores):
    groups = defaultdict(lambda:defaultdict(dict))
    for data,metrics in ((rois,("roi_nmse","roi_ssim","failed","excess")), (global_scores,("global_nmse",))):
        for row in data:
            for m in metrics:
                if m in ("failed","excess") and not row["frozen"]:
                    continue
                value = row[m]
                target = groups[row["stage"],m][row["policy"]]
                key = row["exam"],row["slice"],row.get("roi")
                check(key not in target and np.isfinite(value), "duplicate or invalid measure")
                target[key] = value
    summaries, contrasts, exams = [], [], []
    check(len(groups)==10, "missing stage or measure")
    for (stage,m),policies in sorted(groups.items()):
        expected = 146 if m in ("failed","excess") else 131 if m=="global_nmse" else 340
        keys = sorted(policies[NEW])
        labels = sorted({k[0] for k in keys})
        check(len(keys)==expected and len(labels)==(9 if expected==146 else 15)
              and policies.keys()=={NEW,OLD,RANDOM,*plan["controls"]},"wrong groups")
        info = dict(stage=stage,metric=m,n=expected,exams=len(labels))
        means = {}
        for name,g in policies.items():
            check(g.keys()==policies[NEW].keys(),"unpaired policy")
            means[name] = [fmean(g[k] for k in keys if k[0]==e) for e in labels]
            summaries.append(dict(**info,policy=name,mean=fmean(means[name]),pooled=fmean(g.values()),
                                  failures=sum(g.values()) if m=="failed" else None))
        for a,b in plan["contrasts"]:
            diff = [fmean(policies[a][k]-policies[b][k] for k in keys if k[0]==e) for e in labels]
            lo,hi = m42_compare.bootstrap(diff)
            contrasts.append(dict(**info,a=a,b=b,delta=fmean(diff),lo=lo,hi=hi,lower=sum(v<0 for v in diff),
                                  equal=diff.count(0),higher=sum(v>0 for v in diff)))
            for e,delta in zip(labels,diff):
                exams.append(dict(stage=stage,metric=m,a=a,b=b,exam=e,delta=delta))
    return summaries, contrasts, exams


def score(args,plan,cases):
    roi,global_scores,proof = collect(args,plan,cases)
    check(len(proof)==131*7,"incomplete replay")
    summary, contrasts, exams = aggregate(plan,roi,global_scores)
    out = args.out/"results"
    out.mkdir()
    for name,data in (("roi_paired",roi),("slices",global_scores),("summary",summary),
                      ("contrasts",contrasts),("exam_deltas",exams)):
        table(out/(name+".csv"),data)
    with (out/"replay.jsonl").open("x") as f:
        for r in proof:
            f.write(json.dumps(r,allow_nan=False)+"\n")
    write_json(out/"verification.json", dict(plan=sha(args.out/"plan.json"), code=sha(Path(__file__)),
               gate=sha(args.out/"gate.json"), schedules=sha(args.out/"schedules.csv"),
               files={p.name:sha(p) for p in out.iterdir()},new=131,reused=786,additional=15,
               eligible=340,frozen=146,frozen_exams=9,bootstrap_seed=1,bootstrap_repeats=10000))
