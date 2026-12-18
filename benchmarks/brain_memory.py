"""CPU parent for E1-3. Use preverified artifacts and a fresh process per measurement."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from unet_gptq.evaluation.brain_memory_contract import (intervals, require, schedule, validate_result,
                                                        validate_triplet)

WORKER = ROOT/"benchmarks/brain_memory_worker.py"
AC = Path("/sys/class/power_supply/AC1/online")
ATTEMPTS = 2
TIMEOUT = 480


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    temp = path.with_suffix(".tmp")
    with temp.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
    require(not path.exists(),"existing file")
    temp.rename(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code():
    stage = ROOT/"stratch/brain_ddpm_scratch_v1/src/brain_ddpm_scratch_v1"
    files = [Path(__file__).resolve(), WORKER, *stage.glob("*.py")]
    files += [ROOT/"src/unet_gptq"/f for f in (
        "quantization/brain_weight_only.py", "evaluation/brain_memory_inputs.py",
        "evaluation/brain_memory_contract.py","evaluation/m4_plan.py","evaluation/roi_eval.py",
        "evaluation/paired.py","train/brain_fp.py","diffusion/brain_coarse_refine.py")]
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}


def smi(query):
    return subprocess.check_output(["nvidia-smi","--query-"+query,"--format=csv,noheader,nounits"],
                                   timeout=10,text=True).strip()


def monitor():
    info = smi("gpu=name,uuid,driver_version,power.limit,temperature.gpu,clocks.sm,pstate,utilization.gpu")
    require("\n" not in info, "multiple GPUs")
    name,uuid,driver,limit,temp,clock,state,util = map(str.strip,info.split(","))
    pids = smi("compute-apps=pid")
    return dict(time=time.time(),name=name,uuid=uuid,driver=driver,power_limit=limit,
                ac=AC.read_text().strip() if AC.exists() else None,temp=temp,clock=clock,pstate=state,
                util=util,pids=[int(k) for k in pids.splitlines()])


def stable(sample, expected, pid=None):
    return (all(sample[k]==expected[k] for k in ("name","uuid","driver","power_limit","ac"))
            and all(p==pid for p in sample["pids"]))


def idle(expected):
    for _ in range(10):
        s = monitor()
        if stable(s,expected):
            return s
        time.sleep(1)
    raise RuntimeError("GPU still occupied or environment changed")


def launch(out, folder, job, inputs, env):
    folder.mkdir()
    save(folder/"job.json",job)
    samples = [idle(env["initial"])]
    info = dict(**job, start=time.time(), status="failed", issue="", pid=None, returncode=None)
    try:
        with (folder/"worker.log").open("x") as log:
            proc = subprocess.Popen([sys.executable,"-B",str(WORKER),str(folder)],stdout=log,stderr=log)
            info["pid"] = proc.pid
            try:
                while proc.poll() is None:
                    if time.time()-info["start"] > TIMEOUT:
                        raise TimeoutError("child timeout")
                    try:
                        proc.wait(5)
                    except subprocess.TimeoutExpired:
                        samples.append(monitor())
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                info["returncode"] = proc.returncode
        samples.append(idle(env["initial"]))
        if proc.returncode:
            reason = load(folder/"error.json") if (folder/"error.json").exists() else {}
            raise RuntimeError(str(reason) or "worker failure")
        require(all(stable(s,env["initial"],proc.pid) for s in samples), "GPU contention or power drift")
        r = load(folder/"result.json")
        require(r["process_id"] == proc.pid, "PID mismatch")
        validate_result(r,job,inputs,env["cuda"]["device_uuid"])
        info["result_sha256"] = sha(folder/"result.json")
        info["status"] = "success"
        return r
    except BaseException as exc:
        info["issue"] = f"{type(exc).__name__} {exc}"
        raise
    finally:
        info["end"] = time.time()
        save(folder/"monitor.json",samples)
        save(folder/"process.json",info)


def prepare(out):
    inputs = load(out/"inputs.json")
    verified = load(out/"verified.json")
    require(len(verified["checks"])==55 and max(x["relative_l2"] for x in verified["checks"])<.02,"G1")
    s = monitor()
    require(not s["pids"] and s["name"] == verified["cuda"]["gpu"] and
            s["uuid"].removeprefix("GPU-").lower()==verified["cuda"]["device_uuid"].removeprefix("GPU-").lower(),
            "busy GPU or device mismatch")
    env = dict(cuda=verified["cuda"], initial=s, nvml_peak=None,
               reason="Optional per-process memory sampling disabled. nvidia-smi used for occupancy only.",
               power_mode="AC and driver power limit if exposed. OS power profile unavailable.")
    save(out/"environment.json",env)
    plan = dict(run_id=out.parent.name,weight_kind="model",order=list(schedule()),attempts=ATTEMPTS,
                timeout=TIMEOUT, inputs=sha(out/"inputs.json"), code=code(), env=sha(out/"environment.json"),
                verified=sha(out/"verified.json"), warmup=1,t3=1,t4=3, polling_seconds=5,
                timing="synchronized wall clock, GPU-resident inputs through final DC, diagnostics=False",
                arms=dict(A="original_bf16",B="dense_w4_bf16",C="packed_w4"), primary="C-B T4 peak allocated",
                counts=dict(evaluation=72,setup=3,measured=216), independent_unit="case")
    require(set(inputs["cases"])=={"setup","s1","s2","s3","s4"}, "coverage")
    save(out/"plan.json",plan)


def execute(out, setup_only):
    plan, env, inputs = [load(out/f) for f in ("plan.json","environment.json","inputs.json")]
    require(plan["code"] == code() and plan["env"]==sha(out/"environment.json")
            and plan["inputs"]==sha(out/"inputs.json") and plan["verified"]==sha(out/"verified.json")
            and plan["order"] == list(map(list,schedule())), "frozen plan mismatch")
    require(sha(out/"plan.json")== (out/"plan.sha256").read_text().strip(), "plan drift")
    history = {}
    for block,key,order in schedule():
        if setup_only and block:
            break
        prefix = f"b{block}-{key}"
        done = out/(prefix+".json")
        if done.exists():
            results = [load(out/name/"result.json") for name in load(done)]
            validate_triplet(results)
        else:
            for attempt in range(1,ATTEMPTS+1):
                tag = f"{prefix}-try{attempt}"
                if list(out.glob(tag+"-*")):
                    continue
                results = []
                try:
                    for i,arm in enumerate(order):
                        name = f"{tag}-{i}-{arm}"
                        job = dict(id=name,run_id=plan["run_id"],case=key,weight_kind="model",arm=arm,
                                   attempt=attempt,block=block,position=i,inputs=plan["inputs"],plan=sha(out/"plan.json"))
                        r = launch(out,out/name,job,inputs,env)
                        results.append(r)
                        print(name, "PASS", flush=True)
                    validate_triplet(results)
                    for r in results:
                        prior = history.get((key,r["arm"]))
                        if prior:
                            require(prior == (r["proofs"][0],r["quality"]), "between-block output drift")
                    save(done,[r["id"] for r in results])
                    break
                except Exception as e:
                    save(out/(tag+"-failure.json"),dict(issue=str(e),case=key,block=block,attempt=attempt))
                    print(tag, "failed",type(e).__name__,flush=True)
                    if not (isinstance(e,TimeoutError) or "GPU contention" in str(e)):
                        raise
            require(done.exists(), "retry limit reached")
        for r in results:
            history[key,r["arm"]] = (r["proofs"][0],r["quality"])
    processes = sorted([load(p) for p in out.glob("b*/process.json")],key=lambda r:r["start"])
    intervals(processes)
    print("Independent processes finished",len(processes),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("command",choices=("plan","setup","run"))
    args = parser.parse_args()
    out = args.out.resolve()
    with (out/"launcher.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.command=="plan":
            prepare(out)
            with (out/"plan.sha256").open("x") as f:
                f.write(sha(out/"plan.json")+"\n")
        else:
            execute(out,args.command=="setup")
