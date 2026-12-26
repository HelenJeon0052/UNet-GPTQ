"""Compare old C12, Coarse-only SSE Top-12 and five fixed 12+0 controls."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import validation as v
from ..paired import check, load, read_csv, sha, table, write_json
from ..m4_plan import calls

NEW, OLD, RANDOM = "C12F0", "S2-C12-old", "Random-12+0"


def capacity(bits, available):
    """Cache entries correspond to a contiguous all-A4 prefix starting at call 0."""
    check(len(bits) == 120 and set(bits) <= {4, 8} and available >= 0, "invalid prefix")
    return min(bits.index(8) if 8 in bits else 120, available)


def prepare(args):
    prior, cases, volumes = v.prepare(args)
    args.reuse = args.out.parent/"m4-2-s2-20261224"
    check(load(args.reuse/"plan.json") == prior, "different M4-2 provenance")
    scores = read_csv(args.sensitivity/"per_case.csv")
    check(len(scores) == 360, "incomplete calibration")
    gain = np.array([float(r["E4"])-float(r["E8"]) for r in scores]).reshape(3,120).mean(0)
    check(np.isfinite(gain).all() and all(int(r["call_index"]) == i%120 for i,r in enumerate(scores)),
          "bad training trace")
    order = sorted(range(100), key=lambda j: (-gain[j], j))
    bits = v.remeasure.bits(order[:12])
    csv = Path("docs/m/M4-S2-call-reference.csv")
    schedule = read_csv(csv)
    for j,(r,c) in enumerate(zip(schedule, calls(), strict=True)):
        check((int(r["call0"]), r["stage"], int(r["t"]), int(r["draw"]), int(r["stage_call0"])) ==
              (j,c["stage"],c["t"],j+1,j if j<100 else j-100), "reference table changed")
    gate = {k:[int(r[k]) for r in schedule] for k in ("C6F6","C6F0")}
    check(gate["C6F6"] == prior["arms"]["S2-C12-L2"] == v.remeasure.bits(
          order[:6]+sorted(range(100,120),key=lambda j:(-gain[j],j))[:6])
          and gate["C6F0"] == gate["C6F6"][:100]+[4]*20, "wrong gate schedules")
    controls = prior["controls"][OLD]
    reuse = {n:prior["arms"][n] for n in [OLD,*controls]}
    check(bits == [4]*88+[8]*12+[4]*20 and len(controls)==5 and len({tuple(b) for b in [bits,*reuse.values()]})==7
          and all(b[:100].count(8)==12 and b[100:]==[4]*20 for b in reuse.values()), "unexpected allocation")
    plan = dict(schema=1, backend="W4 FP32 activation fake quantization", provenance=prior["provenance"],
                cases=prior["cases"], original_plan=sha(args.reuse/"plan.json"), protocol=sha(args.protocol),
                scales=sha(args.frozen), train_scores=sha(args.sensitivity/"per_case.csv"),
                call_table=sha(csv), code=sha(Path(__file__)), schedule=calls(), gate=gate, arms={NEW:bits},
                reuse=reuse, controls=controls, seeds=prior["random_seeds"], noise_seed=1,
                bootstrap_seed=1, repeats=10000, contrasts=[[NEW,OLD],[NEW,RANDOM],[OLD,RANDOM]],
                cohort="additional", reference="M3 W4 and ZF", audit=prior["audit"], caching=False,
                primary="final ROI magnitude NMSE, exam weighted", torch_version=str(torch.__version__))
    return plan, cases, volumes


def branch_sample(net, hooks, scales, bits, obs, mask, alpha, noise, cache=()):
    prefix = capacity(bits, len(cache))
    trace, first = [], []
    schedule = calls()

    def denoise(x, t):
        j = len(trace)
        check(t.item() == schedule[j]["t"], "shifted call")
        if j == 100:
            first.append(x.clone())
        if j < prefix:
            before, y = cache[j]
            check(torch.equal(before,x) and before.dtype==x.dtype and bits[j]==4, "wrong cached input")
        else:
            hooks.mode, hooks.scales, hooks.seen = bits[j], scales[j], {}
            y = net(x,t)
            check(hooks.seen == dict.fromkeys(hooks.layers,bits[j]), "missing input site")
        trace.append(bits[j])
        return y

    rec = v.runner.coarse_refine(denoise, obs, mask, acs_width=24, alpha_bar=alpha, samples=1,
                                  sense_step=.8, noise=noise)
    v.m4_plan.verify_trace(rec.trace)
    check(trace==bits and len(first)==1, "incomplete branch")
    expected = v.runner.m2.channels(rec.coarse)
    check(expected.dtype == first[0].dtype and torch.equal(expected,first[0]), "wrong Refine input")
    return rec,first[0]


def fingerprint(x):
    return dict(shape=list(x.shape),dtype=str(x.dtype),sha256=v.runner.digest(x.cpu().numpy()))


@torch.inference_mode()
def gate_check(args, plan, case, volumes):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    net, _, step, kind = v.runner.m2.load_fp(args.trial/"run/selected_fp.pt",args.manifest,24,"cpu")
    check((step,kind)==(100000,"model"),"wrong FP")
    net.load_state_dict(torch.load(args.trial/"w4-g64/model/weights_w4.pt",map_location="cpu",weights_only=True))
    net.eval().cuda()
    alpha = v.cosine_alpha_bar(1000,"cuda")
    scales = v.scale_sequence(load(args.frozen))
    path = v.runner.checked_path(args.data_root,volumes[case["record_index"]],verify_hash=True)
    meta, mask, zf, obs, ref = v.runner.read_case(case,path)
    v.check_reference(meta,case,plan)
    p = Path(meta["noise_file"])
    bank = np.load(p,allow_pickle=False)
    check(sha(p)==case["noise_sha256"] and np.array_equal(bank,v.runner.draw_noise(1,1,mask.shape)),
          "wrong noise")
    observed = v.runner.digest(obs.numpy())
    obs, mask, noise = obs.cuda(), mask.cuda(), torch.from_numpy(bank).cuda()
    evidence = {}
    with v.runner.LoggedInputs(net) as hooks:
        check(len(hooks.layers)==55 and all(x.keys()==hooks.layers.keys() for x in scales),"wrong scales")
        for name,bits in plan["gate"].items():
            rec, first = branch_sample(net,hooks,scales,bits,obs,mask,alpha,noise)
            check(np.array_equal(zf,rec.zero_filled.cpu().numpy()) and float(rec.scale)==case["acs_scale"],
                  "wrong ZF or ACS")
            if name=="C6F6":
                with np.load(args.reuse/"0/S2-C12-L2.npz",allow_pickle=False) as z:
                    v.verify_output(z,"S2-C12-L2",meta,case,load(args.reuse/"plan.json"),zf,observed)
                    check(np.array_equal(z["coarse"],rec.coarse.cpu().numpy())
                          and np.array_equal(z["refined"],rec.image.cpu().numpy()),"C6F6 replay differs")
            evidence[name] = dict(coarse=fingerprint(rec.coarse), first_refine=fingerprint(first))
            with (args.out/(name+"-gate.npz")).open("xb") as f:
                np.savez(f,coarse=rec.coarse.cpu().numpy(),refined=rec.image.cpu().numpy(),
                         first_refine=first.cpu().numpy(),trace=json.dumps(rec.trace,allow_nan=False))
    check(evidence["C6F6"]==evidence["C6F0"],"Coarse/Refine branch mismatch")
    write_json(args.out/"gate.json",dict(passed=True,position=0,evidence=evidence,
               plan=sha(args.out/"plan.json"), archives={n:sha(args.out/(n+"-gate.npz")) for n in evidence}))
    print("Gate passed: C6F6 replay and C6F0 branch verified", flush=True)


def main(args):
    plan,cases,volumes = prepare(args)
    if args.action=="prepare":
        args.out.mkdir()
        write_json(args.out/"plan.json",plan)
        schedules = {**plan["gate"], **plan["arms"], **plan["reuse"]}
        table(args.out/"schedules.csv",[dict(**c, **{k:v[j] for k,v in schedules.items()})
                                        for j,c in enumerate(calls())])
        print("Frozen 1 new and 6 existing 12+0 policies")
        return
    check(plan==load(args.out/"plan.json"),"changed plan")
    if args.action=="run" and not (args.out/"gate.json").exists():
        gate_check(args,plan,cases[0],volumes)
    gate = load(args.out/"gate.json")
    check(gate["passed"] and gate["plan"]==sha(args.out/"plan.json")
          and all(sha(args.out/(k+"-gate.npz"))==h for k,h in gate["archives"].items()),"invalid gate")
    if args.action=="run":
        # v.reconstruct only fills its prefix cache for S2-B0, absent in this run.
        v.reconstruct(args,plan,cases,volumes)
    else:
        from .coarse12_stats import score
        score(args,plan,cases)


if __name__=="__main__":
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    main(v.parse())
