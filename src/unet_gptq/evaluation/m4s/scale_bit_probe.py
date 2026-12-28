"""Optional kernel microbenchmark on identical activations from S2 AllA8."""
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import sys

import torch

from ..paired import check, load, read_csv, sha, table, write_json
from . import scale_bit as sb, scale_bit_stats as stats
from .scale_bit import bench, kernel

CALLS = (0,99,100,119)


def run(root):
    costs = stats.timing(root)["cost_effects"]
    if not any(r["metric"]=="seconds" and r["contrast"] in ("S0_A8-S0_A4","S2_A8-S2_A4")
               and r["estimate"]<0 for r in costs):
        print("No measured A8 time advantage. Probe skipped.")
        return
    plan = sb.checked(root)
    check(bench.environment()==load(root/"environment.json"), "different environment")
    sb.telemetry()
    key = bench.KEYS[0]
    name = "S2_A8"
    selectors = {n:sb.selector(plan,n) for n in ("S0","S2")}
    s = selectors["S2"]
    net = sb.model(plan)
    policy,layers = kernel.install(net,sb.grids(plan),s)
    _,obs,opts = bench.replay(plan,key)
    rows = []

    def measure(layer_name,layer,args):
        j = s.j
        if j not in CALLS:
            return
        x = args[0]
        previous = {}
        start = (CALLS.index(j)+len(rows)//4)%4
        for n in sb.ARMS[start:]+sb.ARMS[:start]:
            arm = plan["arms"][n]
            bits = arm["bits"][j]
            scale = kernel.fp32(selectors[arm["scale_id"]].scales[j][layer_name][bits])
            q = kernel.quantize(x,bits,scale)
            y = kernel.product(layer,x,q,bits,scale)
            if j>=100:
                if bits in previous:
                    check(torch.equal(previous[bits],y),"different Refine outputs on identical input")
                previous[bits] = y
            rows.append(dict(policy=n,call0=j,stage=s.calls[j]["stage"],layer=layer_name,
                             elements=x.numel(),bits=bits,code_bytes=q.numel(),
                             quantize_pack_ms=kernel.elapsed(lambda:kernel.quantize(x,bits,scale)),
                             product_ms=kernel.elapsed(lambda:kernel.product(layer,x,q,bits,scale))))

    with ExitStack() as stack:
        for n,layer in layers.items():
            handle = layer.register_forward_pre_hook(lambda m,a,key=n:measure(key,m,a))
            stack.callback(handle.remove)
        result,_ = kernel.trajectory(net,policy,s,plan["arms"][name]["bits"],obs,opts)
    expected, = [r["integer_output"] for r in read_csv(root/"backend_quality.csv")
                 if r["policy"]==name and r["slice"]==key]
    check(bench.mem.fingerprint(result.image.cpu().numpy())==expected and
          len({(r["call0"],r["layer"],r["policy"]) for r in rows})==len(rows)==880,"probe drift")
    table(root/"kernel_breakdown.csv",rows)
    write_json(root/"probe.json",dict(trajectory=name,slice=key,calls=CALLS,repeats=3,
               source=sha(Path(__file__)),data=sha(root/"kernel_breakdown.csv"),
               plan=sha(root/"plan.json"),refine_equal=True))


if __name__=="__main__":
    os.umask(0o077)
    root = Path(sys.argv[1])
    with torch.inference_mode(), (root/"runner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
