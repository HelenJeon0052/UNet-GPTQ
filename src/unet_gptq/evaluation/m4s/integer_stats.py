"""Aggregate M4-4 within each permutation before giving each slice equal weight."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean,median

import numpy as np

from ..paired import check, load, read_csv, sha, table, write_json
from .integer_bench import CORE, SOURCE, KEYS

MEMORY = ("start_allocated","start_reserved","peak_allocated","peak_reserved","extra_allocated","extra_reserved")


def distribution(values):
    q1,m,q3 = np.percentile(values,[25,50,75],method="linear")
    return dict(mean=fmean(values),median=m,q1=q1,q3=q3,iqr=q3-q1,minimum=min(values),maximum=max(values))


def collect(folder):
    plan = load(folder/"plan.json")
    proofs = load(folder/"diagnostics.json")
    check(all(sha(folder/k)==h for k,h in proofs.items()), "changed diagnostics")
    outputs = {(r["slice"],r["policy"]):r["integer_output"] for r in read_csv(folder/"backend_quality.csv")}
    raw,mem,blocks = [],[],[]
    for key in KEYS:
        for j,order in enumerate(plan["permutations"]):
            for label,arms in (("core",order),("source",[SOURCE])):
                root = folder/"blocks"/f"{key}-{j}-{label}"
                files = load(root/"complete.json")
                check(len(files)==len(arms) and len({Path(k).parent for k in files})==1, "incomplete block")
                for file,digest in files.items():
                    check(sha(root/file)==digest,"changed measurement")
                    data = load(root/file)
                    n = data["policy"]
                    check(n in arms and data["slice"]==key and data["output"]==outputs[key,n]
                          and data["diagnostic"]==sha(folder/"diagnostics.json"),"wrong timing arm")
                    info = dict(slice=key,permutation=j,block=label,policy=n,order=arms.index(n),
                                attempt=Path(file).parent.name,pid=data["pid"])
                    runs = data["measured"]
                    check([r["repeat"] for r in runs]==[1,2,3],"wrong repeats")
                    for row in runs:
                        check(0<row["seconds"]<float("inf") and all(row["extra_"+m]==
                              row["peak_"+m]-row["start_"+m]>=0 for m in ("allocated","reserved")),
                              "invalid time or peak")
                        raw.append(dict(**info,repeat=row["repeat"],seconds=row["seconds"]))
                        mem.append(dict(**info,repeat=row["repeat"],**{m:row[m] for m in MEMORY}))
                    blocks.append(dict(**info,median_s=median(r["seconds"] for r in runs),
                                       load_pack_check_s=data["load_pack_check_s"],warmup_s=data["warmup"]["seconds"],
                                       **{m:max(r[m] for r in runs) for m in MEMORY}))
    check(len(blocks)==len({(b["slice"],b["permutation"],b["policy"]) for b in blocks})==96,
          "missing or duplicated worker")
    return raw,mem,blocks


def aggregate(blocks):
    byslice,summary,paired = [],[],[]
    lookup = {(r["slice"],r["permutation"],r["policy"]):r for r in blocks}
    for name in (*CORE,SOURCE):
        selected = []
        for key in KEYS:
            group = [lookup[key,j,name] for j in range(6)]
            row = dict(slice=key,policy=name,**distribution([r["median_s"] for r in group]),
                       **{m:max(r[m] for r in group) for m in MEMORY})
            byslice.append(row)
            selected.append(row)
        summary.append(dict(policy=name,**distribution([r["median"] for r in selected]),
                            **{m:max(r[m] for r in selected) for m in MEMORY}))
    for a,b in (("C6F6","B0"),("AllA8","B0"),("C6F6","AllA8"),(SOURCE,"B0")):
        for metric in ("median_s",*MEMORY):
            values = []
            for key in KEYS:
                diffs = [lookup[key,j,a][metric]-lookup[key,j,b][metric] for j in range(6)]
                values.append(median(diffs))
                paired.append(dict(candidate=a,baseline=b,metric=metric,slice=key,**distribution(diffs)))
            paired.append(dict(candidate=a,baseline=b,metric=metric,slice="equal_weight",**distribution(values)))
    for r in summary:
        r["speedup_vs_B0"] = summary[0]["mean"]/r["mean"]
    return byslice,summary,paired


def summarize(folder):
    raw,mem,blocks = collect(folder)
    slices,summary,paired = aggregate(blocks)
    files = {"timing_raw":raw,"memory":mem,"blocks_summary":blocks,"slices":slices,
             "summary":summary,"paired":paired}
    for n,rows in files.items():
        table(folder/(n+".csv"),rows)
    write_json(folder/"verified.json",dict(diagnostics=sha(folder/"diagnostics.json"),workers=len(blocks),
               measurements=len(raw),uncached_calls=len(raw)*120,code=sha(Path(__file__)),
               files={k+".csv":sha(folder/(k+".csv")) for k in files}))
