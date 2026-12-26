"""M4-3 S2 allocation sweep. Keep prior score archives separate from diagnostic probes."""
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch

from ..paired import check, load, read_csv, sha, table, write_json
from . import branch_replay as replay, coarse12 as c, validation as v

COARSE = "m4-3-s2-c12f0-20261225"
BASE = "m4-2-s2-20261224"
SWEEP = ("C12F0", "C9F3", "C6F6", "C3F9", "C0F12")
PRIMARY = {
    "C6F6-C6F0": {"C6F6": 1, "C6F0": -1},
    "C0F6-B0": {"C0F6": 1, "B0": -1},
    "C6F6-C6F6_late": {"C6F6": 1, "C6F6_late": -1},
    "C6F6-C12F0": {"C6F6": 1, "C12F0": -1},
    "interaction": {"C6F6": 1, "C6F0": -1, "C0F6": -1, "B0": 1},
}


def allocation(gains, refine_count):
    check(len(gains) == 120 and np.isfinite(gains).all() and refine_count in (0,3,6,9,12), "bad gains")
    ranked = lambda group: sorted(group, key=lambda j: (-gains[j], j))
    return v.remeasure.bits(ranked(range(100))[:12-refine_count] + ranked(range(100,120))[:refine_count])


def schedules(args, original, prior, diagnostic):
    rows = read_csv(Path("docs/m/M4-S2-call-reference.csv"))
    branch = replay.schedules(rows, original)
    check(diagnostic["arms"] == branch and diagnostic["diagnostic_only"] == ["boundary_102"], "wrong gate")
    arms = {n: branch[n] for group in replay.GROUPS for n in group}
    scores = read_csv(args.sensitivity/"per_case.csv")
    gain = np.array([float(r["E4"])-float(r["E8"]) for r in scores]).reshape(3,120).mean(0)
    reuse = {"B0":"S2-B0", "C6F6":"S2-C12-L2", "C3F9":"S2-C12-Norm", "C12F0":"C12F0"}
    controls = {}
    for name, f in zip(SWEEP, range(0,13,3), strict=True):
        bits = allocation(gain,f)
        if name in branch:
            check(branch[name] == bits, "mismatched Top-12")
        arms[name] = bits
        controls[name] = []
        for seed in v.m4_plan.SEEDS:
            rng = np.random.default_rng(seed)
            ids = set(rng.choice(100,12-f,replace=False))
            ids.update(100+rng.choice(20,f,replace=False))
            label = f"S2-Random-{12-f}-{f}-{seed}"
            controls[name].append(label)
            arms[label] = v.remeasure.bits(ids)
            if label in prior["arms"]:
                reuse[label] = label
    check(all(arms[k] == (original if k == c.NEW else prior)["arms"][n] for k,n in reuse.items()),
          "reuse schedule mismatch")
    check(len(arms) == len({tuple(b) for b in arms.values()}) == 34 and len(reuse) == 19
          and tuple(branch["boundary_102"]) not in {tuple(b) for b in arms.values()}, "duplicate or diagnostic arm")
    return arms, reuse, controls


def prepare(args):
    original, cases, volumes = c.prepare(args)
    co = args.out.parent/COARSE
    prior = load(args.reuse/"plan.json")
    check(original == load(co/"plan.json"), "C12F0 plan mismatch")
    gate = co/"recheck"
    diag, result, comparison = (load(gate/n) for n in ("branch_plan.json","branch_replay.json","comparison.json"))
    check(result["passed"] and result["plan"] == sha(gate/"branch_plan.json")
          and diag["plan"] == sha(co/"plan.json") == comparison["plan"] and comparison["verified"]
          and comparison["archives"] == 917 and comparison["original"] == sha(co/"results/verification.json")
          and diag["code"] == sha(Path(replay.__file__)), "invalid prior evidence")
    replay.verify_groups(result["evidence"])
    arms, reuse, controls = schedules(args, original, prior, diag)
    contrasts = dict(PRIMARY)
    for n in SWEEP:
        if n != c.NEW and n+"-C12F0" not in contrasts:
            contrasts[n+"-C12F0"] = {n:1,c.NEW:-1}
        contrasts[n+"-random"] = {n:1, "mean-"+n:-1}
    plan = dict(arms=arms, reuse=reuse, controls=controls, contrasts=contrasts,
                provenance=original["provenance"], protocol=original["protocol"], cases=original["cases"],
                audit=original["audit"], sensitivity=original["train_scores"], seeds=original["seeds"],
                noise_seed=1, bootstrap_seed=1, repeats=10000, cohort="additional", backend=original["backend"],
                original_917=dict(proof=sha(gate/"comparison.json"), policies=[c.NEW,*original["reuse"]]),
                diagnostic=dict(proof=sha(gate/"branch_replay.json"), policies=list(diag["arms"]), quality=False),
                schedule=c.calls(), code=sha(Path(__file__)), torch=str(torch.__version__))
    return plan,cases,volumes


def read_inputs(args, case, volumes, paths, plan):
    rid = case["record_index"]
    if rid not in paths:
        paths[rid] = v.runner.checked_path(args.data_root,volumes[rid],verify_hash=True)
    meta,mask,zf,obs,ref = v.runner.read_case(case,paths[rid])
    v.check_reference(meta,case,plan)
    path = Path(meta["noise_file"])
    bank = np.load(path,allow_pickle=False)
    check(sha(path) == case["noise_sha256"] and np.array_equal(bank,v.runner.draw_noise(1,1,mask.shape)),
          "different noise")
    return meta, mask, zf, obs, ref, bank


def model(args):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    net,_,step,kind = v.runner.m2.load_fp(args.trial/"run/selected_fp.pt",args.manifest,24,"cpu")
    check((step,kind) == (100000,"model"), "unexpected FP")
    net.load_state_dict(torch.load(args.trial/"w4-g64/model/weights_w4.pt",map_location="cpu",weights_only=True))
    return net.eval().cuda()


def location(root, plan, i, name):
    label = plan["reuse"].get(name,name)
    path = root if name not in plan["reuse"] else root.parent/(COARSE if name == c.NEW else BASE)
    return path/str(i)/(label+".npz"), label


@torch.inference_mode()
def run(args,plan,cases,volumes):
    net = model(args)
    alpha = v.cosine_alpha_bar(1000,"cuda")
    scales = v.scale_sequence(load(args.frozen))
    paths = {}
    pending = [n for n in plan["arms"] if n not in plan["reuse"]]
    check(pending[0]=="C0F6" and len(pending)==15, "bad cache source")
    with v.runner.LoggedInputs(net) as hooks, (args.out/"runner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(len(hooks.layers)==55 and len(scales)==120 and all(s.keys()==hooks.layers.keys() for s in scales),
              "bad scales")
        for i,case in enumerate(cases):
            dest = args.out/str(i)
            dest.mkdir(exist_ok=True)
            if (dest/"complete.json").exists():
                proof = load(dest/"complete.json")
                check(proof["plan"]==sha(args.out/"plan.json") and set(proof["files"])==set(pending)
                      and all(sha(dest/(n+".npz"))==h for n,h in proof["files"].items()), "changed slice")
                continue
            meta,mask,zf,obs,_,bank = read_inputs(args,case,volumes,paths,plan)
            observed = v.runner.digest(obs.numpy())
            inputs = obs.cuda(),mask.cuda(),alpha,torch.from_numpy(bank).cuda()
            cache, groups = [], {}
            for name,bits in plan["arms"].items():
                file,label = location(args.out,plan,i,name)
                if file.exists() and name!="C0F6":
                    with np.load(file,allow_pickle=False) as z:
                        p = v.verify_output(z,label,meta,case,load(file.parent.parent/"plan.json"),zf,observed)
                        groups[name] = p["images"]["coarse"]
                    continue
                check(name not in plan["reuse"], "missing prior archive")
                def capture(module, data, y):
                    if len(cache)<100:
                        check(hooks.mode==4, "invalid cache source")
                        cache.append((data[0].clone(),y.clone()))
                handle = net.register_forward_hook(capture) if name=="C0F6" else None
                prefix = c.capacity(bits,len(cache))
                try:
                    full = c.branch_sample(net,hooks,scales,bits,*inputs,cache=cache if prefix else ())
                finally:
                    if handle is not None:
                        handle.remove()
                check(len(cache)==100,"missing prefix")
                result,first = full
                if i==0 and prefix:
                    replay.verify_pair(full,c.branch_sample(net,hooks,scales,bits,*inputs))
                check(float(result.scale)==case["acs_scale"] and np.array_equal(result.zero_filled.cpu().numpy(),zf),
                      "wrong ZF or scale")
                images = dict(coarse=result.coarse.cpu().numpy(),refined=result.image.cpu().numpy())
                p = dict(policy=name,bits=bits,sites=55,shared_prefix=prefix,replay=True,
                         full_repeat=bool(i==0 and prefix),mask=case["mask_sha256"],noise=case["noise_sha256"],
                         reference=case["reference_sha256"],w4=case["w4_npz_sha256"],observed=observed,
                         scale=sha(args.frozen),trace=result.trace,zf=v.runner.digest(zf),
                         first_refine=c.fingerprint(first),images={k:v.runner.digest(x) for k,x in images.items()})
                if not file.exists():
                    tmp = file.with_suffix(".tmp")
                    with tmp.open("wb") as f:
                        np.savez(f,**images,proof=json.dumps(p,allow_nan=False))
                    tmp.replace(file)
                with np.load(file,allow_pickle=False) as z:
                    check(v.verify_output(z,name,meta,case,plan,zf,observed)==p, "different replay")
                groups[name] = p["images"]["coarse"]
                if i==0:
                    print("Verified",name,prefix,flush=True)
            for group in (*replay.GROUPS,("B0","C0F12",*plan["controls"]["C0F12"])):
                check(len({groups[n] for n in group})==1, "different branch point")
            write_json(dest/"complete.json",dict(plan=sha(args.out/"plan.json"),
                       files={n:sha(dest/(n+".npz")) for n in pending}))
            print(f"Verified {i+1}/{len(cases)} slices",flush=True)


if __name__=="__main__":
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    args = v.parse()
    plan,cases,volumes = prepare(args)
    if args.action=="prepare":
        args.out.mkdir()
        write_json(args.out/"plan.json",plan)
        table(args.out/"schedules.csv",[dict(**r,**{n:b[j] for n,b in plan["arms"].items()})
                                        for j,r in enumerate(c.calls())])
    else:
        check(load(args.out/"plan.json")==plan,"changed plan")
        if args.action=="run":
            run(args,plan,cases,volumes)
        else:
            from .refine_stats import score
            score(args,plan,cases)
