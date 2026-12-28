"""M4-4 scale × bit. Frozen inputs and independent CUDA workers for the 2×2 design."""
import argparse
import csv
import fcntl
import inspect
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from ..paired import check, load, read_csv, sha, table, write_json
from . import integer_bench as bench, integer_compare as previous, integer_s2 as kernel
from . import refine, validation as v

ARMS = ("S0_A4", "S0_A8", "S2_A4", "S2_A8")
MIXED = ("C0F12", "S2-Sigma8", "S2_A8")
MODULE = "unet_gptq.evaluation.m4s.scale_bit"


def schedules(mixed):
    result = {n: dict(scale_id=n[:2], bits=[int(n[-1])]*120) for n in ARMS}
    for name, ids in zip(MIXED[:2], (range(100,112), (96,97,*range(100,110))), strict=True):
        bits = [8 if i in ids else 4 for i in range(120)]
        check(mixed[name] == bits, "changed mixed policy")
        result[name] = dict(scale_id="S2", bits=bits)
    check(len({(a["scale_id"],tuple(a["bits"])) for a in result.values()}) == 6, "merged arms")
    return result


def orders(rows):
    rename = dict(zip(previous.POLICIES, ARMS, strict=True))
    expected = {k:[[rename[n] for n in b] for b in blocks] for k,blocks in previous.orders().items()}
    actual = [(r["slice_key"],int(r["block0"]),[r[f"run{i}"] for i in range(1,5)]) for r in rows]
    check(actual == [(k,i,b) for k in bench.KEYS for i,b in enumerate(expected[k])]
          and {tuple(b) for _,_,b in actual} == set(itertools.permutations(ARMS)), "incorrect order")
    return expected


class AbsMax:
    """Use the original table at every call, with stage-specific audit keys."""
    log = kernel.Selector.log
    validate = kernel.Selector.validate

    def __init__(self, policy):
        check(policy["zero_point"] == 0 and policy["integer_bounds"] == {"4":[-8,7],"8":[-128,127]},
              "unexpected code range")
        self.calls = [dict(c, scale_group="all") for c in v.m4_plan.calls()]
        check(policy["stage_t"] == [[c["stage"],c["t"]] for c in self.calls], "S0 schedule")
        d = {n:{int(b):kernel.fp32(x) for b,x in scales.items()} for n,scales in policy["scales"].items()}
        self.layers = sorted(d)
        check(len(d)==55 and all(set(x)=={4,8} and all(np.isfinite(t) and t>0 for t in x.values())
                                 for x in d.values()), "invalid S0 scales")
        self.unique = {(stage,"all"):d for stage in ("coarse","refine")}
        self.scales = [self.unique[c["stage"],c["scale_group"]] for c in self.calls]
        self.record = self.j = None


def selector(plan, mode):
    check(mode in ("S0","S2"), "unknown scale")
    data = load(Path(plan["tables"][mode]))
    return AbsMax(data) if mode=="S0" else kernel.Selector(data)


def verify_scales(base, bank, frozen):
    check(base["scales"] == bank["tables"]["layer_absmax"]["all"]
          == frozen["scales"]["refine"]["all"], "AbsMax substitution")
    s0, s2 = AbsMax(base), kernel.Selector(frozen)
    check(s0.layers == s2.layers and len(s2.unique)==8, "scale coverage")
    for i,c in enumerate(s2.calls):
        stage = "coarse" if i<100 else "refine"
        key = bank["groups"]["logsnr"][i] if i<100 else "all"
        method = "logsnr_mse" if i<100 else "layer_absmax"
        check(c["stage"]==stage and c["scale_group"]==key and
              frozen["scales"][stage][key]==bank["tables"][method][key], "scale boundary")


def verify_files(files, root=Path(".")):
    check(files and all(sha(root/k)==h for k,h in files.items()), "input or evidence changed")


def freeze(a):
    from benchmarks import brain_integer
    prior, cases, volumes = v.prepare(a)
    policy = a.root/"baseline/policy.json"
    bank = a.root/"fit/scales.json"
    base, frozen = load(policy), load(a.frozen)
    verify_scales(base, load(bank), frozen)
    cal = a.root/"baseline/activation_calibration.json"
    hashes = frozen["source_sha256"]
    check(sha(cal)==hashes["calibration"] and sha(bank)==hashes["fit"] and
          len(frozen["calibration_cases"])==3 and load(cal)["cases"]==frozen["calibration_cases"]
          and base["w4_sha256"]==hashes["w4"] and load(a.previous)["scales"]==base["scales"],
          "calibration changed")
    files = [policy,bank,cal,a.previous,a.protocol,a.cases,a.orders,a.root/"audit/manifest.json",
             a.root/"audit/frozen_keys.csv",a.root/"audit/wide.csv",Path(__file__),Path(previous.__file__),
             Path(v.runner.__file__),Path(bench.roi_eval.__file__),Path(inspect.getfile(v.runner.coarse_refine)),
             Path(inspect.getfile(v.runner.measured_calibration)),Path(inspect.getfile(v.cosine_alpha_bar))]
    for folder in (a.pilot,a.four):
        proof = load(folder/"verified.json")
        check(sha(folder/"diagnostics.json")==proof["diagnostics"], "prior evidence")
        verify_files(load(folder/"diagnostics.json"),folder)
        files.extend([folder/"plan.json",folder/"backend_quality.csv",folder/"diagnostics.json"])
    old, four = (load(p/"plan.json") for p in (a.pilot,a.four))
    verify_files(old["sources"])
    check(all(old[k]==four[k] for k in ("inputs","grid","scales","schedule","manifest","trial","kernel"))
          and old["kernel"]==brain_integer.BACKEND and old["schedule"]==v.m4_plan.calls()
          and Path(old["scales"])==a.frozen and Path(old["trial"])==a.trial
          and Path(old["manifest"])==a.manifest and Path(old["data_root"])==a.data_root,
          "prior model or schedule mismatch")
    arms = schedules(four["arms"])
    check(old["arms"]["B0"]==prior["arms"]["S2-B0"]==[4]*120 and
          old["arms"]["AllA8"]==four["arms"]["AllA8"]==[8]*120 and
          prior["arms"]["S2-Sigma8"]==arms["S2-Sigma8"]["bits"], "arm drift")
    grid = Path(old["grid"])
    manifest = grid.parent/"manifest.json"
    art = load(manifest)
    layers = list(art["layers"].values())
    check(sorted(len(x["shape"]) for x in layers)==[2]*16+[4]*39
          and all(x["config"]["bits"]==4 and x["config"]["group_size"]==64 and
                  x["config"]["symmetric"] for x in layers)
          and sha(grid)==art["quantization_parameters_sha256"]
          and sha(grid.parent/"weights_w4.pt")==art["w4_checkpoint_sha256"]==hashes["w4"]
          and sha(a.trial/"run/selected_fp.pt")==art["fp_checkpoint_sha256"]==hashes["fp"], "W4 drift")
    files.append(manifest)
    inp = Path(old["inputs"])
    pilot = load(inp/"inputs.json")
    cp = a.closure/"frozen/plan.json"
    closure = load(cp)
    check(sha(cp)==load(cp.parent/"complete.json")["plan"] and closure["arms"]["B0"]==[4]*120
          and closure["provenance"]["previous"]==sha(a.previous), "Closure drift")
    files.append(cp)
    for mode in ("integer","fake"):
        folder = a.closure/("measure-"+mode)
        verify_files(load(folder/"complete.json")["files"], folder)
        files.append(folder/"measurements.csv")
    for key,record in zip(bench.KEYS,closure["cases"],strict=True):
        c = pilot["cases"][key]
        check(c["role"]==record["role"]=="evaluation" and record["slice_index"]==8
              and c["record"]==record["record_index"] and c["record"] not in {x["record_index"] for x in cases}
              and all(c[k]==record[k+"_sha256"] for k in ("mask","noise","source")), "pilot overlap")
        path = v.runner.checked_path(a.data_root,volumes[c["record"]],verify_hash=True)
        y,mask,noise,_ = bench.mem.replay(inp,key,pilot)
        check(path.resolve()==(a.data_root/c["file"]).resolve()
              and torch.equal(v.runner.m2.read_observation(path,8,mask.numpy()),y)
              and np.array_equal(noise.numpy(),v.runner.draw_noise(1,1,mask.shape)), "pilot replay")
        files.append(inp/(key+".npy"))
    for i in {c["record_index"] for c in cases}:
        v.runner.checked_path(a.data_root,volumes[i],verify_hash=True)
    check(len({r["exam"] for r in read_csv(a.root/"audit/frozen_keys.csv")})==9, "fixed cohort")
    plan = {k:old[k] for k in ("inputs","trial","manifest","data_root","grid","schedule","kernel")}
    plan.update(arms=arms, orders=orders(read_csv(a.orders)), tables={"S0":str(policy),"S2":str(a.frozen)},
                seed=1, acs_width=24, sense_step=.8, samples=1, cache=False, repeats=3, warmups=1,
                cases=str(a.cases), audit=str(a.root/"audit"), provenance=prior["provenance"],
                pilot=str(a.pilot), four=str(a.four), closure=str(a.closure), bootstrap=10000,
                sources={**old["sources"],**{str(p):sha(p) for p in files}})
    a.out.mkdir()
    shutil.copyfile(a.orders,a.out/"orders.csv")
    plan["sources"][str(a.out/"orders.csv")] = sha(a.orders)
    write_json(a.out/"plan.json",plan)
    write_json(a.out/"lock.json",{"plan.json":sha(a.out/"plan.json")})
    print("Frozen 24 blocks, 4 pilot slices, 131 additional slices and 6 distinct policies.")


def checked(root):
    verify_files(load(root/"lock.json"),root)
    plan = load(root/"plan.json")
    verify_files(plan["sources"])
    return plan


def model(plan):
    args = SimpleNamespace(trial=Path(plan["trial"]),manifest=Path(plan["manifest"]))
    return refine.model(args)


def grids(plan):
    return torch.load(plan["grid"],map_location="cpu",weights_only=True)


def telemetry():
    fields = "temperature.gpu,clocks.sm,clocks.mem,power.draw,power.limit,utilization.gpu,driver_version"
    def smi(query):
        return subprocess.check_output(["nvidia-smi",query,"--format=csv,noheader,nounits"],text=True).strip()
    data = dict(zip(fields.split(","),smi("--query-gpu="+fields).split(", "),strict=True))
    others = [p for p in smi("--query-compute-apps=pid").splitlines() if p.isdigit() and int(p)!=os.getpid()]
    check(not others and bench.ac()=="1","other GPU process or AC disconnected")
    return data


def prior_outputs(plan):
    saved = {}
    for mode in ("integer","fake"):
        records = read_csv(Path(plan["closure"])/("measure-"+mode)/"measurements.csv")
        for i,key in enumerate(bench.KEYS):
            hashes = [r["image_sha256"] for r in records if int(r["position"])==i and r["policy"]=="B0"]
            check(len(hashes)==3 and len(set(hashes))==1,"inconsistent Closure repeats")
            saved[key,"S0_A4",mode] = hashes[0]
    for folder in ("pilot","four"):
        for r in read_csv(Path(plan[folder])/"backend_quality.csv"):
            if r["policy"] in ("B0","AllA8"):
                name = "S2_A4" if r["policy"]=="B0" else "S2_A8"
                for mode in ("integer","fake"):
                    h = r[mode+"_output"]
                    check(saved.setdefault((r["slice"],name,mode),h)==h,"prior S2 drift")
    check(len(saved)==24,"incomplete prior outputs")
    return saved


def diagnose(root):
    plan = checked(root)
    previous_hash = prior_outputs(plan)
    write_json(root/"environment.json",bench.environment())
    write_json(root/"gpu.json",telemetry())
    net, refnet, grid = model(plan),model(plan),grids(plan)
    selectors = {mode:selector(plan,mode) for mode in ("S0","S2")}
    checks = [dict(scale_id=mode,**r) for mode,s in selectors.items()
              for r in kernel.layer_checks(net,grid,s)]
    check(len(checks)==1100,"missing layer checks")
    table(root/"layer_checks.csv",checks)
    policy,layers = kernel.install(net,grid,selectors["S0"])
    results = []
    with (root/"scale_audit.csv").open("x",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("slice","policy","call0","stage","t","layer","bits","scale_group",
                         "fake_scale_value","integer_scale_value"))
        for key in bench.KEYS:
            case,obs,opts = bench.replay(plan,key)
            path = Path(plan["data_root"])/case["file"]
            with h5py.File(path,"r") as h:
                full = torch.from_numpy(h["kspace"][8].astype(np.complex64))
            for n in ARMS:
                arm = plan["arms"][n]
                s,bits = selectors[arm["scale_id"]],arm["bits"]
                for name,layer in layers.items():
                    layer.scales = kernel.ScaleLookup(s,name)
                with kernel.Fake(refnet,s) as fake:
                    a,left = kernel.trajectory(refnet,fake,s,bits,obs,opts,trace=True)
                b,right = kernel.trajectory(net,policy,s,bits,obs,opts,trace=True)
                for log in (left,right):
                    s.validate(log,bits)
                check(left==right and a.trace==b.trace==case["trace"]
                      and all(torch.equal(getattr(a,k),getattr(b,k)) for k in ("scale","sensitivity","zero_filled")),
                      "wrong input or lookup")
                writer.writerows((key,n,*l,r[-1]) for l,r in zip(left,right,strict=True))
                ref = ((a.sensitivity.cpu().conj()*v.runner.ifft2c(full)).sum(0)/a.scale.cpu()).numpy()
                x,y = a.image.cpu().numpy(),b.image.cpu().numpy()
                denom = np.linalg.norm(x.astype(np.complex128))
                check(denom>0,"zero fake output norm")
                rel = float(np.linalg.norm((y-x).astype(np.complex128))/denom)
                check(np.isfinite(rel),"invalid output")
                r,t = bench.quality(path,ref,x),bench.quality(path,ref,y)
                row = dict(slice=key,policy=n,lookups=len(left),complex_relative_l2=rel,
                           fake_nmse=r["nmse"],integer_nmse=t["nmse"],delta_nmse=t["nmse"]-r["nmse"],
                           fake_ssim=r["ssim"],integer_ssim=t["ssim"],delta_ssim=t["ssim"]-r["ssim"])
                for mode,image in (("integer",y),("fake",x)):
                    h = bench.mem.fingerprint(image)
                    check(previous_hash.get((key,n,mode),h)==h, f"{n} {mode} output drift")
                    row[mode+"_output"] = h
                results.append(row)
                del a,b
                print("Verified",key,n,len(left),flush=True)
    check(len(results)==16,"incomplete diagnostics")
    table(root/"backend_quality.csv",results)
    names = ("plan.json","orders.csv","environment.json","gpu.json","layer_checks.csv",
             "scale_audit.csv","backend_quality.csv")
    write_json(root/"diagnostics.json",{n:sha(root/n) for n in names})


def single(root,key,name,out):
    started = perf_counter()
    plan = checked(root)
    check(name in ARMS and bench.environment()==load(root/"environment.json"),"changed environment")
    arm = plan["arms"][name]
    s = selector(plan,arm["scale_id"])
    net = model(plan)
    policy,_ = kernel.install(net,grids(plan),s)
    case,obs,opts = bench.replay(plan,key)
    expected, = [r["integer_output"] for r in read_csv(root/"backend_quality.csv")
                 if r["slice"]==key and r["policy"]==name]
    torch.cuda.synchronize()
    load_s = perf_counter()-started
    runs = []
    for i in range(4):
        before = telemetry()
        torch.cuda.synchronize()
        a,r = torch.cuda.memory_allocated(),torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        result,_ = kernel.trajectory(net,policy,s,arm["bits"],obs,opts)
        torch.cuda.synchronize()
        elapsed = perf_counter()-start
        pa,pr = torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()
        after = telemetry()
        digest = bench.mem.fingerprint(result.image.cpu().numpy())
        check(result.trace==case["trace"] and digest==expected,"wrong worker result")
        del result
        runs.append(dict(repeat=i,seconds=elapsed,start_allocated=a,start_reserved=r,
                         peak_allocated=pa,peak_reserved=pr,extra_allocated=pa-a,extra_reserved=pr-r,
                         before=before,after=after,output=digest))
    write_json(out,dict(slice=key,policy=name,pid=os.getpid(),load_pack_check_s=load_s,warmup=runs[0],
                        measured=runs[1:],diagnostic=sha(root/"diagnostics.json"),output=expected))


def campaign(root):
    plan = checked(root)
    cmd = [sys.executable,"-B","-u","-m",MODULE]
    if not (root/"diagnostics.json").exists():
        subprocess.run([*cmd,"diagnose",str(root)],check=True)
    verify_files(load(root/"diagnostics.json"),root)
    for key,rows in plan["orders"].items():
        for j,order in enumerate(rows):
            block = root/"blocks"/f"{key}-{j}"
            block.mkdir(parents=True,exist_ok=True)
            if (block/"complete.json").exists():
                record = load(block/"complete.json")
                check(record["order"]==order and len(record["files"])==4, "partial block")
                verify_files(record["files"],block)
                continue
            for trial in range(2):
                dest = block/f"attempt-{len(list(block.glob('attempt-*')))}"
                dest.mkdir()
                try:
                    for name in order:
                        with (dest/(name+".log")).open("x") as stream:
                            subprocess.run([*cmd,"single",str(root),key,name,str(dest/(name+".json"))],
                                           stdout=stream,stderr=subprocess.STDOUT,check=True)
                except subprocess.CalledProcessError:
                    print("Rejected attempt",key,j,name,flush=True)
                    if trial:
                        raise
                    continue
                write_json(block/"complete.json",dict(order=order,files={str(p.relative_to(block)):sha(p)
                                                          for p in dest.glob("*.json")}))
                print("Complete block",key,j,flush=True)
                break


def main():
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    action = sys.argv[1]
    if action=="prepare":
        parser = argparse.ArgumentParser()
        for name in ("root","frozen","sigma","trial","profile","prepared","previous","protocol","manifest",
                     "out","data-root","sensitivity","pilot","four","closure","orders"):
            parser.add_argument("--"+name,type=Path,required=True)
        freeze(parser.parse_args(sys.argv[2:]))
        return
    root = Path(sys.argv[2])
    if action=="single":
        single(root,sys.argv[3],sys.argv[4],Path(sys.argv[5]))
    elif action=="diagnose":
        diagnose(root)
    elif action=="run":
        with (root/"runner.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            campaign(root)
    else:
        raise ValueError("use prepare or run")


if __name__=="__main__":
    with torch.inference_mode():
        main()
