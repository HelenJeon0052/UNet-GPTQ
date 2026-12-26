"""Balanced four-policy follow-up to M4-4, on the same four evaluation slices."""
import csv
import fcntl
import itertools
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from ..paired import check, load, read_csv, sha, table, write_json
from . import integer_bench as bench, integer_s2 as kernel, refine, validation as v

POLICIES = ("C0F12", "C3F9", bench.SOURCE, "AllA8")
OLD = "m4-4-s2-integer-20261225"
SWEEP = "m4-3-s2-refine-20261225"


def orders():
    # Each slice has all six permutations of the 12-call policies. Insert AllA8
    # once per position across slices for each permutation, with reversed pairs.
    result = {}
    positions = ((0,1,0), (1,0,1), (2,2,3), (3,3,2))
    for key,(a,b,c) in zip(bench.KEYS,positions,strict=True):
        blocks = []
        for seq,j in zip(itertools.permutations(POLICIES[:3]), (a,b,c,3-b,3-c,3-a),strict=True):
            row = list(seq)
            row.insert(j,POLICIES[3])
            blocks.append(row)
        result[key] = blocks
    return result


def schedules(sweep, old):
    arms = {n: (sweep if n in POLICIES[:2] else old)["arms"][n] for n in POLICIES}
    indices = (range(100,112),range(97,109),[96,97,*range(100,110)],range(120))
    for (n,bits),ids in zip(arms.items(),indices,strict=True):
        check(bits==[8 if j in ids else 4 for j in range(120)], "wrong frozen calls for "+n)
    return arms


def freeze(args):
    prior = args.out.parent/OLD
    sweep_dir = args.out.parent/SWEEP
    original = bench.prepare(args)
    diag = load(prior/"diagnostics.json")
    check(original == load(prior/"plan.json") and all(sha(prior/k)==h for k,h in diag.items())
          and sha(prior/"diagnostics.json")==load(prior/"verified.json")["diagnostics"], "M4-4 drift")
    sweep = load(sweep_dir/"plan.json")
    check(sha(sweep_dir/"plan.json")==load(sweep_dir/"results/verification.json")["plan"]
          and sha(args.sensitivity/"per_case.csv")==sweep["sensitivity"]
          and sweep["provenance"]["frozen_scale"]==sha(args.frozen)
          and sweep["schedule"]==original["schedule"], "M4-3 drift")
    arms = schedules(sweep,original)
    rows = read_csv(args.sensitivity/"per_case.csv")
    check(len(rows)==360 and all(int(r["call_index"])==j%120 for j,r in enumerate(rows)), "bad train scores")
    gains = np.array([float(r["E4"])-float(r["E8"]) for r in rows]).reshape(3,120).mean(0)
    check(arms["C0F12"]==refine.allocation(gains,12) and arms["C3F9"]==refine.allocation(gains,9),
          "train schedule drift")
    for path in (Path(__file__),sweep_dir/"plan.json",prior/"diagnostics.json",
                 prior/"backend_quality.csv",prior/"environment.json"):
        original["sources"][str(path)] = sha(path)
    original.pop("separate")
    original.pop("permutations")
    original.update(arms=arms,orders=orders(),baseline="AllA8",prior=str(prior),
                    analysis="slice median of six process medians; paired differences within block",
                    bootstrap_seed=1,bootstrap_repeats=10000)
    args.out.mkdir()
    write_json(args.out/"plan.json",original)
    table(args.out/"schedules.csv",[dict(**spec,**{n:b[j] for n,b in arms.items()})
                                     for j,spec in enumerate(original["schedule"])])
    print("Frozen four policies and 24 blocks",flush=True)


def diagnostics(folder):
    plan,s,net,grids = bench.setup(folder)
    env = bench.environment()
    prior = Path(plan["prior"])
    check(env==load(prior/"environment.json"), "changed M4-4 execution environment")
    archived = {(r["slice"],r["policy"]):r for r in read_csv(prior/"backend_quality.csv")}
    check(len(archived)==16,"incomplete reference")
    write_json(folder/"environment.json",env)
    checks = kernel.layer_checks(net,grids,s)
    check(len(checks)==55*2*plan["scale_groups"], "missing layer checks")
    table(folder/"layer_checks.csv",checks)
    print("Layer checks",len(checks),flush=True)
    refnet = refine.model(SimpleNamespace(trial=Path(plan["trial"]),manifest=Path(plan["manifest"])))
    policy,layers = kernel.install(net,grids,s)
    scores,breakdown = [],[]
    with kernel.Fake(refnet,s) as fake,(folder/"scale_audit.csv").open("x",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("slice","policy",*bench.TRACE,"integer_scale_value"))
        for key in bench.KEYS:
            case,obs,opts = bench.replay(plan,key)
            ref = None
            for name,bits in plan["arms"].items():
                a,left = kernel.trajectory(refnet,fake,s,bits,obs,opts,trace=True)
                b,right = kernel.trajectory(net,policy,s,bits,obs,opts,trace=True)
                for log in (left,right):
                    s.validate(log,bits)
                check(left==right and a.trace==b.trace==case["trace"]
                      and torch.equal(a.zero_filled,b.zero_filled) and torch.equal(a.sensitivity,b.sensitivity)
                      and torch.equal(a.scale,b.scale), "lookup or paired input drift")
                writer.writerows((key,name,*l,r[-1]) for l,r in zip(left,right,strict=True))
                path = Path(plan["data_root"])/case["file"]
                if ref is None:
                    with h5py.File(path,"r") as h:
                        full = torch.from_numpy(h["kspace"][8].astype(np.complex64))
                    ref = ((a.sensitivity.cpu().conj()*v.runner.ifft2c(full)).sum(0)/a.scale.cpu()).numpy()
                    del full
                x,y = a.image.cpu().numpy(),b.image.cpu().numpy()
                r,t = bench.quality(path,ref,x),bench.quality(path,ref,y)
                rel = np.linalg.norm((y-x).astype(np.complex128))/np.linalg.norm(x.astype(np.complex128))
                row = dict(slice=key,policy=name,lookups=len(left),complex_relative_l2=float(rel),
                           fake_nmse=r["nmse"],integer_nmse=t["nmse"],delta_nmse=t["nmse"]-r["nmse"],
                           fake_ssim=r["ssim"],integer_ssim=t["ssim"],delta_ssim=t["ssim"]-r["ssim"],
                           integer_output=bench.mem.fingerprint(y),fake_output=bench.mem.fingerprint(x))
                if name in (bench.SOURCE,"AllA8"):
                    previous = archived[key,name]
                    check(all(previous[k]==row[k] for k in ("integer_output","fake_output"))
                          and all(float(previous[k])==row[k] for k in ("integer_nmse","integer_ssim")),
                          "prior image mismatch")
                scores.append(row)
                if key==bench.KEYS[0] and name in POLICIES[:3]:
                    with kernel.breakdown(layers,s,name,breakdown):
                        probe,_ = kernel.trajectory(net,policy,s,bits,obs,opts)
                    check(torch.equal(probe.image,b.image),"diagnostic altered output")
                    del probe
                print("Verified",key,name,len(right),flush=True)
                del a,b
            del obs,opts
    check(len(scores)==16 and len(breakdown)==3*12*55*2,"incomplete diagnostics")
    table(folder/"backend_quality.csv",scores)
    table(folder/"kernel_breakdown.csv",breakdown)
    files = ("plan.json","schedules.csv","environment.json","layer_checks.csv","scale_audit.csv",
             "backend_quality.csv","kernel_breakdown.csv")
    write_json(folder/"diagnostics.json",{n:sha(folder/n) for n in files})


def campaign(folder):
    plan = load(folder/"plan.json")
    check(plan["orders"]==orders() and not plan["cache"] and plan["repeats"]==3
          and all(sha(Path(k))==h for k,h in plan["sources"].items()), "changed campaign")
    with (folder/"runner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (folder/"diagnostics.json").exists():
            subprocess.run([sys.executable,"-B","-u","-m","unet_gptq.evaluation.m4s.integer_compare",
                            "diagnose",str(folder)],check=True)
        check(all(sha(folder/n)==h for n,h in load(folder/"diagnostics.json").items()),"changed diagnostics")
        for key,perms in plan["orders"].items():
            for j,order in enumerate(perms):
                block = folder/"blocks"/f"{key}-{j}"
                block.mkdir(parents=True,exist_ok=True)
                done = block/"complete.json"
                if done.exists():
                    record = load(done)
                    check(record["order"]==order and all(sha(block/k)==h for k,h in record["files"].items()),
                          "changed prior block")
                    continue
                for trial in range(2):
                    dest = block/f"attempt-{len(list(block.glob('attempt-*')))}"
                    dest.mkdir()
                    try:
                        for n in order:
                            bench.launch("single",folder,key,n,dest/(n+".json"))
                    except subprocess.CalledProcessError:
                        if trial:
                            raise
                        continue
                    write_json(done,dict(order=order,files={str(p.relative_to(block)):sha(p)
                                                           for p in dest.glob("*.json")}))
                    print("Completed",key,j+1,flush=True)
                    break


if __name__=="__main__":
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    with torch.inference_mode():
        if sys.argv[1]=="diagnose":
            diagnostics(Path(sys.argv[2]))
        else:
            args = v.parse()
            if args.action=="prepare":
                freeze(args)
            elif args.action=="run":
                campaign(args.out)
            else:
                from .integer_compare_stats import summarize
                summarize(args.out)
