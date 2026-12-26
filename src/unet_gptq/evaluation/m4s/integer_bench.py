"""M4-4 frozen S2 benchmark. Serial, one interpreter per slice, permutation and policy."""
import csv
import fcntl
import itertools
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from .. import brain_memory_inputs as mem, roi_eval
from ..paired import check, load, read_csv, sha, table, write_json
from . import integer_s2 as kernel, refine, validation as v

CORE = ("B0","C6F6","AllA8")
SOURCE = "S2-Sigma8"
KEYS = ("s1","s2","s3","s4")
TRACE = ("call0","stage","t","layer","bits","scale_key","scale_value")


def ac():
    return Path("/sys/class/power_supply/AC1/online").read_text().strip()


def prepare(args):
    from benchmarks import brain_integer as bi
    prior,_,_ = v.prepare(args)
    frozen = load(args.frozen)
    selector = kernel.Selector(frozen)
    pilot = args.out.parent/"e1-3-20261218-1838/model"
    inputs = load(pilot/"inputs.json")
    closure = args.out.parent/"m4-closure-absmax-20261225/frozen"
    proof = load(closure/"complete.json")
    check(sha(closure/"plan.json")==proof["plan"], "changed pilot plan")
    old = load(closure/"plan.json")
    grid = args.trial/"w4-g64/model/quantization.pt"
    artifact = load(grid.parent/"manifest.json")
    check(inputs["fp"]==artifact["fp_checkpoint_sha256"]==prior["provenance"]["sources"]["fp"]
          and inputs["w4"]==artifact["w4_checkpoint_sha256"]==prior["provenance"]["sources"]["w4"]
          and inputs["grid"]==sha(grid)==artifact["quantization_parameters_sha256"]
          and len(artifact["layers"])==55 and all(r["config"]["group_size"]==64 and
          r["config"]["bits"]==4 and r["config"]["symmetric"] for r in artifact["layers"].values()),
          "W4 source or grid changed")
    arms = {"B0":prior["arms"]["S2-B0"],"C6F6":prior["arms"]["S2-C12-L2"],
            "AllA8":[8]*120,SOURCE:prior["arms"][SOURCE]}
    schedule = read_csv(Path("docs/m/M4-S2-call-reference.csv"))
    for name,bits in arms.items():
        key = "Sigma8_C2F10" if name==SOURCE else name
        check(bits==[int(r[key]) for r in schedule], "different integer schedule")
    volumes = [x for x in load(args.manifest)["volumes"] if x["split"]=="val"]
    for key,record in zip(KEYS,old["cases"],strict=True):
        case = inputs["cases"][key]
        check(case["role"]==record["role"]=="evaluation" and case["record"]==record["record_index"]
              and case["mask"]==record["mask_sha256"] and case["noise"]==record["noise_sha256"]
              and case["source"]==record["source_sha256"] and record["slice_index"]==8, "pilot drift")
        path = v.runner.checked_path(args.data_root,volumes[case["record"]],verify_hash=True)
        check(path.resolve()==(args.data_root/case["file"]).resolve(), "source path drift")
        y,mask,noise,_ = mem.replay(pilot,key,inputs)
        check(torch.equal(v.runner.m2.read_observation(path,8,mask.numpy()),y)
              and np.array_equal(noise.numpy(),v.runner.draw_noise(1,1,mask.shape)), "replay mismatch")
    check(ac()=="1", "AC power required for consistent timing")
    files = [args.frozen,args.manifest,grid,grid.parent/"weights_w4.pt",args.trial/"run/selected_fp.pt",
             pilot/"inputs.json",Path(bi.__file__),Path(kernel.__file__),Path(__file__),Path(v.__file__),
             Path(refine.__file__),Path(mem.__file__)]
    return dict(arms=arms, sources={str(p):sha(p) for p in files}, scales=str(args.frozen), inputs=str(pilot),
                trial=str(args.trial),manifest=str(args.manifest),data_root=str(args.data_root),
                grid=str(grid),scale_groups=len(selector.unique),kernel=bi.BACKEND,cache=False,
                schedule=v.m4_plan.calls(),seed=1, warmups=1,repeats=3,ac=ac(),
                permutations=[list(p) for p in itertools.permutations(CORE)],separate=SOURCE,
                reference="same S2 W4 FP32 fake quantization",cohort="four original evaluation slices")


def environment():
    import triton
    check(torch.cuda.device_count()==1 and "5050 Laptop" in torch.cuda.get_device_name(),"different GPU")
    return dict(gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
                torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                triton=triton.__version__,python=sys.version,numpy=np.__version__,ac=ac(),
                allocator=torch.cuda.get_allocator_backend(),tf32=False,deterministic=True,
                cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"],dtype="FP32 input / packed W4 / A4 or A8",
                cache=False,ptxas=sha(Path(os.environ["TRITON_PTXAS_BLACKWELL_PATH"])))


def setup(folder):
    plan = load(folder/"plan.json")
    check(all(sha(Path(file))==h for file,h in plan["sources"].items()), "changed inputs or code")
    selector = kernel.Selector(load(Path(plan["scales"])))
    args = SimpleNamespace(trial=Path(plan["trial"]),manifest=Path(plan["manifest"]))
    check(ac()==plan["ac"], "power state changed")
    net = refine.model(args)
    grids = torch.load(plan["grid"],map_location="cpu",weights_only=True)
    return plan,selector,net,grids


def replay(plan,key):
    root = Path(plan["inputs"])
    data = load(root/"inputs.json")
    y,mask,noise,_ = mem.replay(root,key,data)
    alpha = v.cosine_alpha_bar(1000,"cpu")
    check(mem.fingerprint(alpha.numpy())==data["alpha"],"different schedule")
    opts = dict(acs_width=24,alpha_bar=alpha.cuda(),samples=1,sense_step=.8,noise=noise.cuda(),diagnostics=False)
    return data["cases"][key],(y.cuda(),mask.cuda()),opts


def quality(path,ref,image):
    magnitude = np.abs(image).astype(float)
    target = np.abs(ref).astype(float)
    _,maps = roi_eval.ssim_maps(target,{"x":magnitude})
    values = dict(nmse=float(np.sum((magnitude-target)**2)/np.sum(target**2)),
                  ssim=roi_eval.mean_ssim(maps["x"]))
    check(np.isfinite(list(values.values())).all(),"invalid reference or image")
    return values


def diagnostics(folder):
    plan,s,net,grids = setup(folder)
    env = environment()
    write_json(folder/"environment.json",env)
    rows = kernel.layer_checks(net,grids,s)
    table(folder/"layer_checks.csv",rows)
    print("Layer checks",len(rows),flush=True)
    refnet = refine.model(SimpleNamespace(trial=Path(plan["trial"]),manifest=Path(plan["manifest"])))
    policy,layers = kernel.install(net,grids,s)
    scores,breakdown = [],[]
    with kernel.Fake(refnet,s) as fake, (folder/"scale_audit.csv").open("x",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("slice","policy",*TRACE,"integer_scale_value"))
        for key in KEYS:
            case,obs,opts = replay(plan,key)
            ref = None
            for name,bits in plan["arms"].items():
                a,left = kernel.trajectory(refnet,fake,s,bits,obs,opts,trace=True)
                b,right = kernel.trajectory(net,policy,s,bits,obs,opts,trace=True)
                for log in (left,right):
                    s.validate(log,bits)
                check(left==right and a.trace==b.trace==case["trace"]
                      and torch.equal(a.zero_filled,b.zero_filled) and torch.equal(a.sensitivity,b.sensitivity)
                      and torch.equal(a.scale,b.scale), "different lookup or reconstruction inputs")
                writer.writerows((key,name,*l,r[-1]) for l,r in zip(left,right,strict=True))
                path = Path(plan["data_root"])/case["file"]
                if ref is None:
                    with h5py.File(path,"r") as h:
                        full = torch.from_numpy(h["kspace"][8].astype(np.complex64))
                    ref = ((a.sensitivity.cpu().conj()*v.runner.ifft2c(full)).sum(0)/a.scale.cpu()).numpy()
                x,y = a.image.cpu().numpy(),b.image.cpu().numpy()
                r,t = quality(path,ref,x),quality(path,ref,y)
                rel = np.linalg.norm((y-x).astype(np.complex128))/np.linalg.norm(x.astype(np.complex128))
                scores.append(dict(slice=key,policy=name,lookups=len(left),complex_relative_l2=float(rel),
                                   fake_nmse=r["nmse"],integer_nmse=t["nmse"],delta_nmse=t["nmse"]-r["nmse"],
                                   fake_ssim=r["ssim"],integer_ssim=t["ssim"],delta_ssim=t["ssim"]-r["ssim"],
                                   integer_output=mem.fingerprint(y),fake_output=mem.fingerprint(x)))
                print("Verified",key,name,len(right),flush=True)
                if key==KEYS[0] and name in ("C6F6",SOURCE):
                    with kernel.breakdown(layers,s,name,breakdown):
                        diag,_ = kernel.trajectory(net,policy,s,bits,obs,opts)
                    check(torch.equal(diag.image,b.image),"microbenchmark interfered with output")
                    del diag
                del a,b
            del obs,opts
    check(len(breakdown)==2*12*55*2 and len(scores)==16,"incomplete diagnostics")
    table(folder/"backend_quality.csv",scores)
    table(folder/"kernel_breakdown.csv",breakdown)
    files = ("plan.json","environment.json","layer_checks.csv","scale_audit.csv",
             "backend_quality.csv","kernel_breakdown.csv")
    write_json(folder/"diagnostics.json",{n:sha(folder/n) for n in files})


def single(folder,key,name,out):
    started = perf_counter()
    plan,s,net,grids = setup(folder)
    check(environment()==load(folder/"environment.json"), "different timing environment")
    policy,layers = kernel.install(net,grids,s)
    del grids
    case,obs,opts = replay(plan,key)
    bits = plan["arms"][name]
    expected = [r["integer_output"] for r in read_csv(folder/"backend_quality.csv")
                if r["slice"]==key and r["policy"]==name]
    check(len(expected)==1 and len(layers)==55,"different case")
    torch.cuda.synchronize()
    load_s = perf_counter()-started
    rows = []
    for rep in range(4):
        check(ac()==plan["ac"], "AC changed before run")
        torch.cuda.synchronize()
        a,r = torch.cuda.memory_allocated(),torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        result,_ = kernel.trajectory(net,policy,s,bits,obs,opts)
        torch.cuda.synchronize()
        elapsed = perf_counter()-start
        pa,pr = torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()
        check(ac()==plan["ac"] and result.trace==case["trace"]
              and mem.fingerprint(result.image.cpu().numpy())==expected[0], "contaminated or wrong output")
        del result
        rows.append(dict(repeat=rep,seconds=elapsed,start_allocated=a,start_reserved=r,peak_allocated=pa,
                         peak_reserved=pr,extra_allocated=pa-a,extra_reserved=pr-r))
    write_json(out,dict(slice=key,policy=name,pid=os.getpid(),load_pack_check_s=load_s,warmup=rows[0],
                        measured=rows[1:],diagnostic=sha(folder/"diagnostics.json"),output=expected[0]))


def launch(*args):
    subprocess.run([sys.executable,"-B","-u","-m","unet_gptq.evaluation.m4s.integer_bench",*map(str,args)],
                   check=True)


def campaign(folder):
    plan = load(folder/"plan.json")
    with (folder/"runner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (folder/"diagnostics.json").exists():
            launch("diagnose",folder)
        check(all(sha(folder/n)==h for n,h in load(folder/"diagnostics.json").items()),"changed diagnostics")
        blocks = folder/"blocks"
        blocks.mkdir(exist_ok=True)
        for key in KEYS:
            for j,order in enumerate(plan["permutations"]):
                for label,arms in (("core",order),("source",[SOURCE])):
                    path = blocks/f"{key}-{j}-{label}"
                    path.mkdir(exist_ok=True)
                    if (path/"complete.json").exists():
                        check(all(sha(path/f)==h for f,h in load(path/"complete.json").items()),"changed block")
                        continue
                    for trial in range(2):
                        attempt = len(list(path.glob("attempt-*")))
                        dest = path/f"attempt-{attempt}"
                        dest.mkdir()
                        try:
                            for n in arms:
                                launch("single",folder,key,n,dest/(n+".json"))
                        except subprocess.CalledProcessError:
                            if trial:
                                raise
                            continue
                        write_json(path/"complete.json",{str(p.relative_to(path)):sha(p) for p in dest.glob("*.json")})
                        print("Completed",key,j,label,flush=True)
                        break


if __name__=="__main__":
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    with torch.inference_mode():
        if sys.argv[1]=="single":
            single(Path(sys.argv[2]),sys.argv[3],sys.argv[4],Path(sys.argv[5]))
        elif sys.argv[1]=="diagnose":
            diagnostics(Path(sys.argv[2]))
        else:
            args = v.parse()
            if args.action=="prepare":
                plan = prepare(args)
                args.out.mkdir()
                write_json(args.out/"plan.json",plan)
            else:
                check(load(args.out/"plan.json")==prepare(args), "different benchmark plan")
                if args.action=="run":
                    campaign(args.out)
                else:
                    from .integer_stats import summarize
                    summarize(args.out)
