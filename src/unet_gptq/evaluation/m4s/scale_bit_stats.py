"""Paired contrasts for uncached integer runs. Units are slices or examinations."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np

from ..m42_compare import bootstrap
from ..paired import check, load, read_csv, sha
from .scale_bit import ARMS, MIXED, bench, verify_files, checked
from .integer_stats import MEMORY, distribution

A,B,C,D = ARMS
SIMPLE = ((C,A),(D,B),(B,A),(D,C))
FOLLOW = ((MIXED[0],D),(MIXED[1],D),(MIXED[0],MIXED[1]))
INTERACTION = "(D-C)-(B-A)"


def contrasts(values, pairs=SIMPLE):
    result = {a+"-"+b:values[a]-values[b] for a,b in pairs}
    if pairs==SIMPLE:
        result[INTERACTION] = (values[D]-values[C])-(values[B]-values[A])
    return result


def effect(metric, name, values):
    lo,hi = bootstrap(values)
    return dict(metric=metric,contrast=name,n=len(values),estimate=fmean(values) if values else None,
                lo=lo,hi=hi,lower=sum(x<0 for x in values),ties=values.count(0),higher=sum(x>0 for x in values))


def timing(root):
    plan = checked(root)
    verify_files(load(root/"diagnostics.json"),root)
    quality = read_csv(root/"backend_quality.csv")
    hashes = {(r["slice"],r["policy"]):r["integer_output"] for r in quality}
    check(len(hashes)==len(quality)==16 and all(int(r["lookups"])==6600 for r in quality),"lookup coverage")
    raw,mem,blocks,events = [],[],[],[]
    diag = sha(root/"diagnostics.json")
    for k,orders in plan["orders"].items():
        for j,order in enumerate(orders):
            folder = root/"blocks"/f"{k}-{j}"
            proof = load(folder/"complete.json")
            files = proof["files"]
            verify_files(files,folder)
            check(proof["order"]==order and len(files)==4 and {p.stem for p in map(Path,files)}==set(ARMS)
                  and len({(folder/f).parent for f in files})==1,"invalid retry")
            for f in files:
                worker = load(folder/f)
                name = worker["policy"]
                runs = worker["measured"]
                check(name==(folder/f).stem and worker["slice"]==k and worker["diagnostic"]==diag and
                      [r["repeat"] for r in runs]==[1,2,3] and worker["warmup"]["repeat"]==0 and
                      all(r["output"]==hashes[k,name]==worker["output"] for r in [worker["warmup"],*runs]),
                      "worker mismatch")
                info = dict(slice=k,block=j,policy=name,position=order.index(name),pid=worker["pid"],
                            attempt=(folder/f).parent.name)
                for r in [worker["warmup"],*runs]:
                    for when in ("before","after"):
                        events.append(dict(**info,repeat=r["repeat"],when=when,**r[when]))
                    if not r["repeat"]:
                        continue
                    check(0<r["seconds"]<float("inf") and all(r["peak_"+m]-r["start_"+m]==r["extra_"+m]>=0
                          for m in ("allocated","reserved")), "invalid measurement")
                    raw.append(dict(**info,repeat=r["repeat"],seconds=r["seconds"]))
                    mem.append(dict(**info,repeat=r["repeat"],**{m:r[m] for m in MEMORY}))
                blocks.append(dict(**info,seconds=median(r["seconds"] for r in runs),
                                   warmup=worker["warmup"]["seconds"],load_s=worker["load_pack_check_s"],
                                   **{m:max(r[m] for r in runs) for m in MEMORY}))
    check(len(raw)==len(mem)==288 and len({b["pid"] for b in blocks})==len(blocks)==96,"incomplete timing")
    slices,summary,paired = cost_effects(blocks)
    return {"timing_raw":raw,"memory":mem,"blocks_summary":blocks,"telemetry":events,
            "timing_slices":slices,"cost_summary":summary,"cost_effects":paired}


def cost_effects(blocks):
    by = {(r["slice"],r["block"],r["policy"]):r for r in blocks}
    check(len(by)==len(blocks)==96, "missing or duplicated worker")
    summary,slices,paired = [],[],[]
    for name in ARMS:
        group = []
        for k in bench.KEYS:
            rows = [by[k,j,name] for j in range(6)]
            group.append(dict(slice=k,policy=name,**distribution([r["seconds"] for r in rows]),
                              **{m:max(r[m] for r in rows) for m in MEMORY}))
        slices.extend(group)
        summary.append(dict(policy=name,**distribution([r["median"] for r in group]),
                            **{m:max(r[m] for r in group) for m in MEMORY}))
    for metric in ("seconds",*MEMORY):
        within = defaultdict(list)
        for k in bench.KEYS:
            diffs = [contrasts({n:by[k,j,n][metric] for n in ARMS}) for j in range(6)]
            for name in diffs[0]:
                within[name].append(median(d[name] for d in diffs))
        for name,vs in within.items():
            paired.append(effect(metric,name,vs))
    return slices,summary,paired


def classify(nmse,zf):
    check(np.isfinite([nmse,zf]).all(),"invalid score")
    return int(nmse>zf)


def summarize(rows, mixed=False):
    policies,pairs = (MIXED,FOLLOW) if mixed else (ARMS,SIMPLE)
    groups = defaultdict(dict)
    for r in rows:
        key = r["exam"],r["slice"],r["roi"]
        n = r["policy"]
        check(n in policies and n not in groups[key], "unexpected policy or duplicate ROI")
        groups[key][n] = r
    check(len(groups)==340 and all(set(g)==set(policies) for g in groups.values()),"incomplete cohort")
    check(all(len({(r["fixed"],r["zf"],r["w4"]) for r in g.values()})==1 for g in groups.values()),
          "different denominators")
    fixed = [k for k,g in groups.items() if g[D]["fixed"]]
    check(len(fixed)==146 and len({k[0] for k in fixed})==9 and
          len({k[0] for k in groups})==15 and len({k[:2] for k in groups})==131,"wrong units")
    valid = [k for k,g in groups.items() if all(r["ssim"] is not None for r in g.values())]
    summary,exams,effects,transitions = [],[],[],[]
    for metric,keys in (("nmse",list(groups)),("ssim",valid),("failed",fixed)):
        by = defaultdict(list)
        for key in keys:
            by[key[0]].append(key)
        means = {}
        for exam in sorted(by):
            scores = {n:fmean(groups[k][n][metric] for k in by[exam]) for n in policies}
            means[exam] = scores
            exams.append(dict(exam=exam,metric=metric,count=len(by[exam]),**scores))
        for n in policies:
            values = [r[n] for r in means.values()]
            lo,hi = bootstrap(values)
            total = sum(groups[k][n][metric] for k in keys)
            summary.append(dict(policy=n,metric=metric,exams=len(by),rois=len(keys),
                                mean=fmean(values) if values else None,lo=lo,hi=hi,
                                pooled=total/len(keys) if keys else None,
                                failures=total if metric=="failed" else None))
        per_exam = [contrasts(row,pairs) for row in means.values()]
        for name in contrasts(dict.fromkeys(policies,0),pairs):
            values = [r[name] for r in per_exam]
            record = effect(metric,name,values)
            count = sum(contrasts({n:groups[k][n][metric] for n in policies},pairs)[name]
                        for k in keys) if metric=="failed" else None
            effects.append(dict(**record,rois=len(keys),count_delta=count,
                                pooled_delta=count/len(keys) if count is not None else None))
    for a,b in pairs:
        cells = [sum((groups[k][b]["failed"],groups[k][a]["failed"])==(x,y) for k in fixed)
                 for x,y in ((0,0),(0,1),(1,0),(1,1))]
        check(sum(cells)==146,"transition coverage")
        transitions.append(dict(candidate=a,baseline=b,both_pass=cells[0],new_fail=cells[1],
                                recovered=cells[2],both_fail=cells[3],delta=cells[1]-cells[2]))
    return dict(roi=rows,exams=exams,summary=summary,effects=effects,transitions=transitions)

