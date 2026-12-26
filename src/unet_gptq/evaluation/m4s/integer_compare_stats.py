"""Summarize four-policy M4-4 results without pooling repeats or earlier timing runs."""
from itertools import combinations
from pathlib import Path
from statistics import fmean, median

import numpy as np

from .. import m42_compare
from ..paired import check, load, read_csv, sha, table, write_json
from .integer_bench import KEYS
from .integer_compare import POLICIES, orders
from .integer_stats import MEMORY, distribution

QUALITY = ("integer_nmse", "integer_ssim", "delta_nmse", "delta_ssim", "complex_relative_l2")


def collect(folder):
    plan = load(folder/"plan.json")
    diag = sha(folder/"diagnostics.json")
    check(plan["orders"]==orders() and all(sha(folder/k)==h for k,h in load(folder/"diagnostics.json").items()),
          "changed diagnostic evidence")
    scores = read_csv(folder/"backend_quality.csv")
    quality = {(r["slice"],r["policy"]):r for r in scores}
    check(len(scores)==len(quality)==16 and all(int(r["lookups"])==6600 for r in scores),"incomplete quality")
    raw,mem,blocks = [],[],[]
    for key,perms in plan["orders"].items():
        for j,order in enumerate(perms):
            root = folder/"blocks"/f"{key}-{j}"
            complete = load(root/"complete.json")
            files = complete["files"]
            check(complete["order"]==order and len(files)==4 and len({Path(f).parent for f in files})==1
                  and {Path(f).stem for f in files}==set(POLICIES), "incomplete block")
            for f,digest in files.items():
                check(sha(root/f)==digest,"changed worker output")
                data = load(root/f)
                name = data["policy"]
                check(name==Path(f).stem and key==data["slice"] and data["diagnostic"]==diag and
                      data["output"]==quality[key,name]["integer_output"], "different worker output")
                info = dict(slice=key,block=j,policy=name,order=order.index(name),attempt=Path(f).parent.name,
                            pid=data["pid"])
                runs = data["measured"]
                check(data["warmup"]["repeat"]==0 and [r["repeat"] for r in runs]==[1,2,3],"bad repeats")
                for r in runs:
                    check(0<r["seconds"]<float("inf") and all(r["peak_"+k]-r["start_"+k]==r["extra_"+k]>=0
                          for k in ("allocated","reserved")), "invalid time or peak")
                    raw.append(dict(**info,repeat=r["repeat"],seconds=r["seconds"]))
                    mem.append(dict(**info,repeat=r["repeat"],**{m:r[m] for m in MEMORY}))
                blocks.append(dict(**info,median_s=median(r["seconds"] for r in runs),
                                   load_pack_check_s=data["load_pack_check_s"],warmup_s=data["warmup"]["seconds"],
                                   **{m:max(r[m] for r in runs) for m in MEMORY}))
    check(len({b["pid"] for b in blocks})==len(blocks)==96, "independent processes not confirmed")
    return raw,mem,blocks,quality


def aggregate(blocks,quality):
    lookup = {(b["slice"],b["block"],b["policy"]):b for b in blocks}
    check(len(lookup)==len(blocks)==96, "missing or duplicate policy in block")
    slices,summary,paired = [],[],[]
    for n in POLICIES:
        group = []
        for key in KEYS:
            rows = [lookup[key,j,n] for j in range(6)]
            scores = {m:float(quality[key,n][m]) for m in QUALITY}
            check(np.isfinite(list(scores.values())).all(),"invalid quality")
            group.append(dict(slice=key,policy=n,**distribution([r["median_s"] for r in rows]),
                              **{m:max(r[m] for r in rows) for m in MEMORY},**scores))
        slices.extend(group)
        summary.append(dict(policy=n,**distribution([r["median"] for r in group]),
                            **{m:max(r[m] for r in group) for m in MEMORY},
                            **{m:fmean(r[m] for r in group) for m in QUALITY}))
    baseline = next(t["mean"] for t in summary if t["policy"]=="AllA8")
    for t in summary:
        t["speedup_vs_AllA8"] = baseline/t["mean"]
    for a,b in combinations(POLICIES,2):
        for metric in ("integer_nmse","integer_ssim","median_s",*MEMORY):
            diffs = []
            for key in KEYS:
                if metric in QUALITY:
                    delta = float(quality[key,a][metric])-float(quality[key,b][metric])
                else:
                    delta = median(lookup[key,j,a][metric]-lookup[key,j,b][metric] for j in range(6))
                diffs.append(delta)
            lo,hi = m42_compare.bootstrap(diffs)
            paired.append(dict(a=a,b=b,metric=metric,n=4,delta=fmean(diffs),lo=lo,hi=hi,
                               lower=sum(x<0 for x in diffs),ties=diffs.count(0),higher=sum(x>0 for x in diffs)))
    return slices,summary,paired


def summarize(folder):
    raw,mem,blocks,quality = collect(folder)
    slices,summary,paired = aggregate(blocks,quality)
    outputs = {"timing_raw.csv":raw,"memory.csv":mem,"blocks_summary.csv":blocks,
               "slices.csv":slices,"summary.csv":summary,"paired.csv":paired}
    for name,rows in outputs.items():
        table(folder/name,rows)
    write_json(folder/"verified.json",dict(diagnostics=sha(folder/"diagnostics.json"),workers=len(blocks),
               measurements=len(raw),uncached_calls=len(raw)*120,code=sha(Path(__file__)),
               files={k:sha(folder/k) for k in outputs}))
