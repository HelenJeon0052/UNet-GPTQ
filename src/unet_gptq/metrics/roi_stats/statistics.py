"""Paired M3-4 effects. Preserve CSV first occurrence order for historical resampling."""
from collections import Counter
from statistics import mean, median
import numpy as np

from .common import (BRANCHES, COHORTS, FAILURES, GLOBAL, METRICS, area, check,
                     count, failure, group, load, read_csv, sha, sign, subset,
                     table, token, unique, write_json)


def bootstrap(values, repeats=20000, seed=1):
    x=np.asarray(values,dtype=np.float64)
    check(x.ndim==1 and np.isfinite(x).all() and repeats>0,"invalid bootstrap input")
    if len(x)<2:
        return None,None
    draws=np.random.default_rng(seed).choice(x,size=(repeats,len(x)),replace=True).mean(1)
    return tuple(np.quantile(draws,[.025,.975],method="linear"))


def effects(rows):
    return {exam:float(np.mean([r["d"] for r in sub])) for exam,sub in group(rows,"group").items()}


def influence(means):
    if len(means)<2:
        return {}
    full=mean(means.values())
    without={g:mean(x for other,x in means.items() if other!=g) for g in means}
    ranks=sorted(means,key=lambda g:-abs(without[g]-full))
    return {g:dict(without=without[g],change=without[g]-full,rank=ranks.index(g)+1) for g in means}


def failures(rows):
    c=Counter(r["failure"] for r in rows)
    passing=c["both_pass"]+c["w4_only"]
    return dict(common_fail=c["common"],w4_only_fail=c["w4_only"],fp_only_fail=c["fp_only"],
                both_pass=c["both_pass"],fp_pass=passing,
                w4_only_fail_rate_all=c["w4_only"]/len(rows) if rows else None,
                w4_only_fail_rate_given_fp_pass=c["w4_only"]/passing if passing else None,
                exams_with_w4_only=len({r["group"] for r in rows if r["failure"]=="w4_only"}))


def paired_rows(d,out):
    check(load(out/"audit/completion.json")["status"]=="PASS","audit not passed")
    provenance=load(out/"audit/provenance.json")
    check(all(sha(d/f)==h for f,h in provenance["inputs"].items()),"inputs changed after audit")
    bx,sl=[read_csv(d/"results"/(name+"_paired.csv")) for name in ("box","slice")]
    for rows,metrics,primary in [(bx,METRICS,"roi_nmse"),(sl,GLOBAL,"magnitude_nmse")]:
        for r in rows:
            for arm in BRANCHES:
                for metric in metrics:
                    k=arm+"_"+metric
                    r[k]=float(r[k]) if r[k] else None
            z,f,w=(r[a+"_"+primary] for a in ("zf","refined_fp","refined_w4"))
            r.update(d=w-f,failure=failure(z,f,w),exam=token(r["group"]),
                     slice_key=token(r["group"],r["series"],int(r["slice"])))
            if primary=="roi_nmse":
                r.update(area=area(int(r["pixels"])),roi_key=token(r["group"],r["series"],int(r["slice"]),r["id"]))
    return bx,sl


def distribution(rows):
    vals=[r["d"] for r in rows]
    q=np.quantile(vals,[.25,.75],method="linear")
    return dict(mean_delta_roi=mean(vals),median_delta_roi=median(vals),q1_roi=q[0],q3_roi=q[1],
                iqr_roi=q[1]-q[0],min_delta_roi=min(vals),max_delta_roi=max(vals),
                positive=sum(x>0 for x in vals),negative=sum(x<0 for x in vals),ties=vals.count(0))


def scope(rows, cohort):
    means=effects(rows)
    ci=bootstrap(list(means.values())) if len(means)>=10 else (None,None)
    loo=influence(means)
    summary=dict(n_exam=len(means),n_slice=count(rows)[1],n_roi=len(rows),
                 mean_delta_exam=float(np.mean(list(means.values()))),ci95=list(ci),
                 median_exam=median(means.values()),min_exam=min(means.values()),max_exam=max(means.values()),
                 exam_positive=sum(d>0 for d in means.values()),exam_negative=sum(d<0 for d in means.values()),
                 exam_ties=sum(d==0 for d in means.values()),order=list(map(token,means)),
                 **distribution(rows),**failures(rows))
    exam_rows,leaves,weighted=[],[],[]
    for g,sub in group(rows,"group").items():
        slices=group(sub,"key")
        weighted.append(mean(mean(x["d"] for x in s) for s in slices.values()))
        base=dict(cohort=cohort,exam=token(g),n_slice=len(slices),n_roi=len(sub),delta=means[g])
        exam_rows.append(dict(**base,**distribution(sub),**failures(sub)))
        if g in loo:
            leaves.append(dict(**base,full=summary["mean_delta_exam"],**loo[g]))
    summary["slice_then_exam"]=mean(weighted)
    for name in ("positive","negative"):
        deltas=[r["d"] for r in rows if sign(r["d"])==name]
        summary["mean_if_"+name]=mean(deltas) if deltas else None
    return summary,exam_rows,leaves


def crosscheck(d,cohort,summary,exams,leaves,rows):
    base=d/"results"
    old=load(base/"qa.json")[cohort]
    check(old["count"]==summary["n_exam"] and abs(old["mean"]-summary["mean_delta_exam"])<1e-15,"QA point mismatch")
    if "ci95" in old:
        check(np.allclose(old["ci95"],summary["ci95"],atol=1e-15,rtol=0) and
              np.allclose(old["leave_one_out"],[r["without"] for r in leaves],rtol=0,atol=1e-15),"CI or LOEO mismatch")
    prev=unique([r for r in read_csv(base/"exam_paired.csv") if r["cohort"]==cohort],lambda r:token(r["group"]))
    check(len(prev)==len(exams) and all(abs(float(prev[x["exam"]]["delta"])-x["delta"])<1e-14
          and x["n_roi"]==int(prev[x["exam"]]["boxes"]) for x in exams),"per-exam mismatch")
    labels=unique([r for r in read_csv(base/"labels.csv") if r["cohort"]==cohort],lambda x:x["label"])
    by_label=group(rows,"label")
    check(labels.keys()==by_label.keys(),"label mismatch")
    for k,sub in by_label.items():
        r=labels[k]
        check(tuple(int(r[f]) for f in ("exams","slices","boxes"))==count(sub)
              and all(sum(x["failure"]==f for x in sub)==int(r[f]) for f in FAILURES),"label counts")
    old=load(base/"summary.json")[cohort]
    check(all(summary[s]==old["box_delta"][k]["n"] for s,k in (("positive","positive"),("negative","negative"),("ties","tie")))
          and Counter(r["failure"] for r in rows)==Counter(old["failures"]), "historical counts")


def compare_fixed(d,bx):
    result=[]
    for r in read_csv(d/"results/fixed_vs_all.csv"):
        rows=subset(bx,"pilot_all" if r["cohort"]=="pilot" else r["cohort"])
        selected={x["group"] for x in rows if int(x["slice"])==8}
        scope_name=r["scope"]
        sub=[x for x in rows if scope_name=="all" or (scope_name=="fixed8" and int(x["slice"])==8)
             or (scope_name=="same_exams_all" and x["group"] in selected)
             or (scope_name=="new_exams_only" and x["group"] not in selected)]
        delta=mean(effects(sub).values())
        check(count(sub)==tuple(int(r[k]) for k in ("exams","slices","boxes"))
              and abs(delta-float(r["delta"]))<1e-14 and all(
                  int(r[f])==sum(x["failure"]==f for x in sub) for f in FAILURES),"fixed8 comparison")
        result.append(dict(r,delta=delta))
    check(len(result)==12,"missing fixed-slice scopes")
    return result


def paired_metrics(rows,metrics):
    for model,base in (("refined_w4","refined_fp"),("coarse_w4","coarse_fp"),
                       ("refined_fp","coarse_fp"),("refined_w4","coarse_w4"),
                       ("refined_fp","zf"),("refined_w4","zf")):
        for metric in metrics:
            a,b=base+"_"+metric,model+"_"+metric
            valid=[x for x in rows if x[a] is not None and x[b] is not None]
            pairs=group(valid,"group")
            def avg(fn):
                return mean(mean(fn(r) for r in sub) for sub in pairs.values()) if pairs else None
            yield dict(comparison=model+"_minus_"+base,metric=metric,n_expected=len(rows),
                       n_valid=len(valid),n_exam=len(pairs),missing=len(rows)-len(valid),
                       baseline_exam=avg(lambda r:r[a]),candidate_exam=avg(lambda r:r[b]),
                       delta_exam=avg(lambda r:r[b]-r[a]),
                       delta_unit=mean(r[b]-r[a] for r in valid) if valid else None)


def directions(boxes,slices):
    by_slice=group(boxes,"key")
    for arm,base in (("refined_fp","zf"),("refined_w4","zf"),("refined_fp","coarse_fp"),
                     ("refined_w4","coarse_w4"),("refined_w4","refined_fp")):
        counts=Counter()
        for s in slices:
            glob=s[arm+"_magnitude_nmse"]-s[base+"_magnitude_nmse"]
            local=[r[arm+"_roi_nmse"]-r[base+"_roi_nmse"] for r in by_slice[s["key"]]]
            counts[sign(glob)]+=1
            counts["loss"]+=int(glob<0 and max(local)>0)
            counts["win"]+=int(glob>0 and min(local)<0)
            counts["dc_down_nmse_up"]+=int(glob>0 and s[arm+"_dc_residual"]<s[base+"_dc_residual"])
        local=[r[arm+"_roi_nmse"]-r[base+"_roi_nmse"] for r in boxes]
        yield dict(comparison=arm+"_minus_"+base,n_slice=len(slices),global_improved=counts["negative"],
                   any_local_loss=counts["loss"],global_worse=counts["positive"],any_local_win=counts["win"],
                   global_tie=counts["tie"],dc_down_nmse_up=counts["dc_down_nmse_up"],n_roi=len(local),
                   local_up=sum(x>0 for x in local),local_down=sum(x<0 for x in local),local_tie=local.count(0))


def analyze(d,out,bx,sl):
    summaries,exams,leaves,fails,metrics,dirs,refine={},[],[],[],[],[],[]
    for g in COHORTS:
        b,s=subset(bx,g),subset(sl,g)
        v,e,l=scope(b,g)
        crosscheck(d,g,v,e,l,b)
        summaries[g]=v
        exams.extend(e)
        leaves.extend(l)
        fails.append(dict(cohort=g,n_exam=v["n_exam"],n_roi=len(b),
                          event_exam_rate=v["exams_with_w4_only"]/v["n_exam"],**failures(b)))
        for level,rows,fields in (("box",b,METRICS),("slice",s,GLOBAL)):
            metrics.extend(dict(cohort=g,level=level,**x) for x in paired_metrics(rows,fields))
        dirs.extend(dict(cohort=g,**r) for r in directions(b,s))
        joint=Counter(tuple(sign(r["refined_"+m+"_roi_nmse"]-r["coarse_"+m+"_roi_nmse"])
                            for m in ("fp","w4")) for r in b)
        refine.extend(dict(cohort=g,fp=a,w4=z,n_roi=n) for (a,z),n in joint.items())
    crossing=[r for r in bx if r["failure"] in ("w4_only","fp_only")]
    legacy=read_csv(d/"results/threshold_crossings.csv")
    check(len(legacy)==len(crossing) and {(r["id"],r["failure"],r["key"]) for r in legacy}==
          {(r["id"],r["failure"],r["key"]) for r in crossing},"threshold mismatch")
    cols=("cohort","exam","slice_key","roi_key","label","pixels","area","background_pixels","ssim_valid_pixels","failure","d")
    cols+=tuple(a+"_"+m for a in BRANCHES for m in METRICS)
    paired=[{k:r[k] for k in cols} for r in bx]
    threshold=[dict(r,fp_minus_zf=r["refined_fp_roi_nmse"]-r["zf_roi_nmse"],
                    w4_minus_zf=r["refined_w4_roi_nmse"]-r["zf_roi_nmse"])
               for r in paired if r["failure"] in ("w4_only","fp_only")]
    for name,rows in (("paired_box_metrics",paired),("paired_exam_metrics",exams),("leave_one_exam_out",leaves),
                      ("failure_summary",fails),("threshold_crossings",threshold),("metric_effects",metrics),
                      ("global_local",dirs),("refine_joint",refine),("fixed_vs_all",compare_fixed(d,bx)),
                      ("metric_validity",read_csv(out/"audit/metric_validity.csv"))):
        table(out/(name+".csv"),rows)
    write_json(out/"bootstrap_summary.json",dict(rng="numpy.default_rng(1).choice",seed=1,repeats=20000,
               order="first occurrence in box_paired.csv within cohort",method="linear percentile",
               cohorts=summaries,qa_match=True))
