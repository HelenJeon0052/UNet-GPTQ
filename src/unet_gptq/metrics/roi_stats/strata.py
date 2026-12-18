"""Prespecified label and inclusive pixel-area strata for the same M3 pairs."""
from statistics import mean, median

from .common import COHORTS, METRICS, group, subset, table, token
from .statistics import bootstrap, distribution, effects, failures, influence, paired_metrics


def summarize(rows, *, cross=False):
    by_exam=group(rows,"group")
    values=effects(rows)
    loo=influence(values)
    n=len(values)
    status=("descriptive_cross" if cross else "single_exam" if n==1 else
            "sparse_2_to_4" if n<5 else "exploratory_exam_bootstrap")
    ci=bootstrap(list(values.values())) if status=="exploratory_exam_bootstrap" else (None,None)
    largest=max(map(len,by_exam.values()))
    pixels=[int(r["pixels"]) for r in rows]
    influential=min(loo,key=lambda g:loo[g]["rank"]) if loo else None
    return dict(n_exam=n,n_slice=len({r["key"] for r in rows}),n_roi_expected=len(rows),
                n_roi_valid=len(rows),mean_delta_exam=mean(values.values()),**distribution(rows),
                **failures(rows),max_exam_roi_share=largest/len(rows),max_exam_boxes=largest,
                ci95_low=ci[0],ci95_high=ci[1],ci_status=status,missing_count=0,
                min_pixels=min(pixels),median_pixels=median(pixels),max_pixels=max(pixels),
                smaller_than_ssim_window=sum(min(r["wh"])<7 for r in rows),
                loeo_min=min((r["without"] for r in loo.values()),default=None),
                loeo_max=max((r["without"] for r in loo.values()),default=None),
                influential_exam=token(influential) if influential else None,
                max_abs_loeo_change=abs(loo[influential]["change"]) if influential else None,
                notes="full-grid SSIM centers, contextual window" if min(pixels)<=64 else "bbox pixel area")


def strata(bx,out):
    import json
    summaries={"label":[],"area":[],"label_area":[]}
    contributions=[]
    metrics={m:[] for m in METRICS}
    for x in bx:
        x["wh"]=json.loads(x["xywh"])[2:]
        x["label_area"]=(x["label"],x["area"])
    for g in COHORTS:
        rows=subset(bx,g)
        for field in summaries:
            groups=group(rows,field)
            for k,sub in sorted(groups.items()):
                name=k if isinstance(k,str) else " | ".join(k)
                base=dict(cohort=g,stratum_type=field,stratum_name=name,
                          label=sub[0]["label"] if field!="area" else "",
                          area_bin=sub[0]["area"] if field!="label" else "")
                summaries[field].append(dict(**base,**summarize(sub,cross=field=="label_area")))
                values=effects(sub)
                loo=influence(values)
                for exam,rs in group(sub,"group").items():
                    contributions.append(dict(**base,exam=token(exam),boxes=len(rs),share=len(rs)/len(sub),
                        mean_delta=values[exam],**loo.get(exam,dict(without=None,change=None,rank=None))))
                for metric in paired_metrics(sub,METRICS):
                    if metric["comparison"]!="refined_w4_minus_refined_fp":
                        continue
                    m=metric["metric"]
                    valid=[r for r in sub if r["refined_fp_"+m] is not None and r["refined_w4_"+m] is not None]
                    pairs=group(valid,"group")
                    diff=[mean(r["refined_w4_"+m]-r["refined_fp_"+m] for r in rs) for rs in pairs.values()]
                    ok=len(pairs)>=5 and field!="label_area"
                    lo,hi=bootstrap(diff) if ok else (None,None)
                    metrics[m].append(dict(**base,**metric,ci95_low=lo,ci95_high=hi,
                        ci_status="exploratory" if ok else "descriptive_cross" if field=="label_area"
                        else "no_valid_pairs" if not pairs else "sparse"))
    for field,rows in summaries.items():
        table(out/(field+"_strata.csv"),rows)
    table(out/"stratum_exam_contributions.csv",contributions)
    folder=out/"stratified_metrics"
    folder.mkdir()
    for name,rows in metrics.items():
        table(folder/(name+".csv"),rows)
