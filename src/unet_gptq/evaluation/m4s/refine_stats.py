"""Paired M4-3 endpoint contrasts, including the difference of differences."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from .. import m42_compare, roi_eval
from ..paired import check, load, read_csv, sha, table, write_json
from . import refine as q, validation as v
from .coarse12_stats import roi_key
from .validation_stats import measure


def collect(args, plan, cases):
    old = args.out.parent/q.BASE/"results-with-legacy"
    co = args.out.parent/q.COARSE
    fixed = {roi_key(r) for r in read_csv(args.root/"audit/frozen_keys.csv")}
    check(sha(old/"roi.csv")==load(old/"verification.json")["files"]["roi.csv"],"changed prior scores")
    previous = {(r["policy"],roi_key(r)):r for r in read_csv(old/"roi.csv")}
    previous.update({(q.c.NEW,roi_key(r)):r for r in read_csv(co/"results/roi_paired.csv")
                     if r["stage"]=="refined" and r["policy"]==q.c.NEW})
    plans = {p:load(p/"plan.json") for p in (args.out.parent/q.BASE, co, args.out)}
    roi, slices, replay = [], [], []
    for i,case in enumerate(cases):
        proof = load(args.out/str(i)/"complete.json")
        check(proof["plan"]==sha(args.out/"plan.json"), "changed run")
        ref = np.load(co/str(i)/"ref.npy",allow_pickle=False)
        check(v.runner.digest(ref)==case["reference_sha256"],"different reference")
        _,mask,meta,zf = roi_eval.load_npz(case["w4_npz"],raw_zf=True)
        v.check_reference(meta,case,plan)
        check(v.runner.digest(mask)==case["mask_sha256"],"different mask")
        masks = roi_eval.roi_masks(case,ref.shape,ref.shape)
        grids = {s:{"ZF":np.abs(zf).astype(float)} for s in ("coarse","refined")}
        observed = None
        for name,bits in plan["arms"].items():
            file,label = q.location(args.out,plan,i,name)
            digest = sha(file)
            with np.load(file,allow_pickle=False) as z:
                p = v.verify_output(z,label,meta,case,plans[file.parent.parent],zf,observed)
                observed = p["observed"]
                check(p["bits"]==bits,"different allocation")
                if name not in plan["reuse"]:
                    prefix = 0 if name=="C0F6" else q.c.capacity(bits,100)
                    check(digest==proof["files"][name] and p["shared_prefix"]==prefix,"different cache")
                    x = v.runner.m2.channels(v.torch.from_numpy(z["coarse"]))
                    check(q.c.fingerprint(x)==p["first_refine"],"different first Refine input")
                for stage,d in grids.items():
                    d[name] = np.abs(z[stage]).astype(float)
                replay.append(dict(p,index=i,arm=name,reused=name in plan["reuse"],sha256=digest))
        for stage,images in grids.items():
            ident = dict(stage=stage,exam=case["group"],slice=case["slice_index"])
            for name,x in images.items():
                if name!="ZF":
                    slices.append(dict(**ident,policy=name,global_nmse=float(np.sum((x-ref)**2)/np.sum(ref**2))))
            for j,values in measure(ref,images,masks):
                key = case["group"],case["slice_index"],j
                z = values.pop("ZF")["roi_nmse"]
                check(float(previous["ZF",key]["roi_nmse"])==z and
                      (key in fixed)==(float(previous["Reference",key]["roi_nmse"])<=z),"different denominator")
                for n,d in values.items():
                    if n in plan["reuse"] and stage=="refined":
                        src = previous[plan["reuse"][n],key]
                        check(all(float(src[m])==x for m,x in d.items()),"changed prior score")
                    roi.append(dict(**ident,roi=j,policy=n,frozen=key in fixed,zf_roi_nmse=z,
                                    **d,failed=int(d["roi_nmse"]>z),excess=d["roi_nmse"]-z))
    return roi,slices,replay


def paired(plan, data, metric, stage):
    groups = defaultdict(dict)
    for r in data:
        if r["stage"]!=stage or (metric in ("failed","excess") and not r["frozen"]):
            continue
        k = r["exam"],r["slice"],r.get("roi")
        g = groups[r["policy"]]
        check(k not in g and np.isfinite(r[metric]), "duplicate or missing score")
        g[k] = r[metric]
    check(groups.keys()==plan["arms"].keys(), "different policy list")
    keys = sorted(groups["B0"])
    exams = sorted({k[0] for k in keys})
    n = 146 if metric in ("failed","excess") else 131 if metric=="global_nmse" else 340
    check(len(keys)==n and len(exams)==(9 if n==146 else 15)
          and all(g.keys()==groups["B0"].keys() for g in groups.values()), "wrong sample")
    for target, controls in plan["controls"].items():
        groups["mean-"+target] = {k:fmean(groups[name][k] for name in controls) for k in keys}
    info = dict(stage=stage,metric=metric,n=n,exams=len(exams))
    summary, contrasts, deltas = [],[],[]
    def by_exam(g):
        return [fmean(g[k] for k in keys if k[0]==e) for e in exams]
    for name,g in groups.items():
        summary.append(dict(**info,policy=name,mean=fmean(by_exam(g)),pooled=fmean(g.values()),
                            failures=round(sum(g.values()),6) if metric=="failed" else None))
    for label,weights in plan["contrasts"].items():
        diff = {k:sum(w*groups[name][k] for name,w in weights.items()) for k in keys}
        values = by_exam(diff)
        lo,hi = m42_compare.bootstrap(values)
        contrasts.append(dict(**info,contrast=label,delta=fmean(values),lo=lo,hi=hi,
                              count_delta=round(sum(diff.values()),6) if metric=="failed" else None,
                              lower=sum(x<0 for x in values),equal=values.count(0),higher=sum(x>0 for x in values)))
        deltas.extend(dict(stage=stage,metric=metric,contrast=label,exam=e,delta=x)
                      for e,x in zip(exams,values,strict=True))
    return summary,contrasts,deltas


def score(args,plan,cases):
    roi,slices,replay = collect(args,plan,cases)
    check(len(replay)==34*131 and sum(p["reused"] for p in replay)==19*131,"missing archives")
    summary,contrasts,deltas = [],[],[]
    for stage in ("coarse","refined"):
        for m in ("roi_nmse","roi_ssim","failed","excess","global_nmse"):
            a,b,d = paired(plan,slices if m=="global_nmse" else roi,m,stage)
            summary.extend(a)
            contrasts.extend(b)
            deltas.extend(d)
    check(all(r["delta"]==0 for r in contrasts if r["stage"]=="coarse" and
              r["contrast"] in set(q.PRIMARY)-{"C6F6-C12F0"}),"Coarse mismatch")
    out = args.out/"results"
    out.mkdir()
    for k,data in (("summary",summary),("contrasts",contrasts),("exam_deltas",deltas),
                   ("roi_paired",roi),("slices",slices)):
        table(out/(k+".csv"),data)
    with (out/"replay.jsonl").open("x") as f:
        for row in replay:
            f.write(json.dumps(row,allow_nan=False)+"\n")
    write_json(out/"verification.json",dict(plan=sha(args.out/"plan.json"),code=sha(Path(__file__)),
               files={p.name:sha(p) for p in out.iterdir()},new=15*131,reused=19*131))
