"""M4-5. Verify frozen endpoints before tracing only the original Sigma8 failures."""
from collections import Counter, defaultdict
import os
from pathlib import Path

import numpy as np
import torch

from .. import roi_eval
from ..paired import check, load, read_csv, sha, table, write_json
from . import validation as v
from .coarse12_stats import roi_key

SOURCE = "S2-Sigma8"


def transition(before, after):
    return ("persistent" if after else "recovered") if before else ("new" if after else "pass")


def timing(values, zf):
    """Input 0 is post-Coarse. Inputs 1..20 are post-DC at call0 100..119."""
    check(len(values)==21 and np.isfinite([*values,zf]).all() and min(*values,zf)>=0, "bad time series")
    fail = [bool(x>zf) for x in values]
    failed = [99+i for i in range(1,21) if fail[i]]
    passes = [99+i for i in range(1,21) if not fail[i]]
    entries = [99+i for i in range(1,21) if fail[i] and not fail[i-1]]
    recoveries = [99+i for i in range(1,21) if not fail[i] and fail[i-1]]
    if not fail[-1]:
        category = "recovered" if any(fail) else "pass"
    elif recoveries:
        category = "relapse"
    else:
        category = "already_failed" if fail[0] else "first_in_refine"
    return dict(category=category,coarse_failed=fail[0],final_failed=fail[-1],
                first_refine_exceedance=failed[0] if failed else None,
                first_pass_to_fail=entries[0] if entries else None,
                last_refine_pass=passes[-1] if passes else None,
                last_pass_including_coarse=max((99+i for i,x in enumerate(fail) if not x), default=None),
                recoveries=len(recoveries),new_crossings=len(entries),final_excess=values[-1]-zf)


def inventory(args):
    prior,cases,volumes = v.prepare(args)
    old = args.out.parent/"m4-2-s2-20261224"
    results = old/"results-with-legacy"
    verification = load(results/"verification.json")
    check(prior==load(old/"plan.json") and verification["plan"]==sha(old/"plan.json")
          and sha(results/"roi.csv")==verification["files"]["roi.csv"],"old scores changed")
    fixed = {roi_key(r) for r in read_csv(args.root/"audit/frozen_keys.csv")}
    raw = read_csv(results/"roi.csv")
    lookup = {(r["policy"],roi_key(r)):r for r in raw}
    check(len(raw)==len(lookup),"duplicate scores")
    eligible = {roi_key(r) for r in raw if r["policy"]==SOURCE}
    def value(n,k):
        return float(lookup[n,k]["roi_nmse"])
    check(len(eligible)==340 and fixed=={k for k in eligible if value("Reference",k)<=value("ZF",k)},
          "different denominator")
    failures = {k for k in fixed if value(SOURCE,k)>value("ZF",k)}
    check(len(failures)==12 and len({k[:2] for k in failures})==11
          and len({k[0] for k in failures})==6, "changed source failures")
    plan = dict(source=SOURCE,policy=prior["arms"][SOURCE],prior=sha(old/"plan.json"),
                roi=sha(results/"roi.csv"),keys=sha(args.root/"audit/frozen_keys.csv"),
                code=sha(Path(__file__)),scale=sha(args.frozen),backend="FP32 fake quantization",
                provenance=prior["provenance"],cohort="additional",eligible=340,denominator=146,
                trace="only the 12 original final failures, after DC, equality passes")
    return plan,prior,cases,volumes,old,lookup,fixed,failures


def endpoints(args,plan,prior,cases,volumes,old,lookup,fixed,failures):
    focus = {k[:2] for k in fixed}
    records = []
    for i,c in enumerate(cases):
        if (c["group"],c["slice_index"]) not in focus:
            continue
        path=old/str(i)
        ref = np.load(path/"ref.npy",allow_pickle=False)
        check(v.runner.digest(ref)==c["reference_sha256"],"invalid reference")
        w4,mask,meta,z = roi_eval.load_npz(c["w4_npz"],raw_zf=True)
        v.check_reference(meta,c,prior)
        check(v.runner.digest(mask)==c["mask_sha256"],"wrong mask")
        images = dict(zf=np.abs(z).astype(float),w4=w4)
        with np.load(path/(SOURCE+".npz"),allow_pickle=False) as archive:
            v.verify_output(archive,SOURCE,meta,c,prior,z)
            for stage in ("coarse","refined"):
                images[stage] = np.abs(archive[stage]).astype(float)
        _,maps=roi_eval.ssim_maps(ref,images)
        for j,roi,m,clipped in roi_eval.roi_masks(c,ref.shape,ref.shape):
            k = c["group"],c["slice_index"],j
            if k not in fixed:
                continue
            size = int(m.sum())
            check(not clipped and size==roi["pixels"]>0,"changed ROI")
            row = dict(exam=k[0],slice=k[1],roi=j,position=i,label=roi["label"],pixels=size,
                       size="small" if size<64 else "medium" if size<256 else "large")
            for name,x in images.items():
                scores=roi_eval.metrics(x,ref,m,np.zeros_like(m),score_map=maps[name])
                for metric in ("roi_nmse","roi_ssim","hf_nmse","gradient_nmse"):
                    value=scores[metric]
                    check((value is None and metric!="roi_nmse") or (value is not None and np.isfinite(value)),
                          "invalid endpoint")
                    row[name+"_"+metric]=value
            for name,policy in (("zf","ZF"),("w4","Reference"),("refined",SOURCE)):
                check(row[name+"_roi_nmse"]==float(lookup[policy,k]["roi_nmse"]), "different ROI NMSE")
            zf_nmse,w,c0,f = (row[n+"_roi_nmse"] for n in ("zf","w4","coarse","refined"))
            check((f>zf_nmse)==(k in failures),"changed source")
            row.update(zf_minus_w4=zf_nmse-w,policy_minus_w4=f-w,policy_minus_zf=f-zf_nmse,
                       stage_transition=transition(c0>zf_nmse,f>zf_nmse))
            records.append(row)
    check(len(records)==146 and {roi_key(r) for r in records}==fixed,"incomplete endpoints")
    counts=Counter(r["stage_transition"] for r in records)
    check(counts["new"]+counts["persistent"]==12,"unpaired failures")
    args.out.mkdir()
    write_json(args.out/"plan.json",plan)
    table(args.out/"roi_146.csv",records)
    table(args.out/"source_failures.csv",[r for r in records if roi_key(r) in failures])
    table(args.out/"stage_transitions.csv",[dict(transition=k,n=counts[k]) for k in ("pass","new","recovered","persistent")])
    print("Checked 146 endpoints on",len(focus),"slices",dict(counts))


@torch.inference_mode()
def replay(args,plan,prior,cases,volumes,old,lookup,fixed,failures):
    check(plan==load(args.out/"plan.json"),"plan changed")
    by_slice=defaultdict(set)
    for k in failures:
        by_slice[k[:2]].add(k[2])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    net,_,step,kind=v.runner.m2.load_fp(args.trial/"run/selected_fp.pt",args.manifest,24,"cpu")
    check((step,kind)==(100000,"model"),"wrong FP")
    net.load_state_dict(torch.load(args.trial/"w4-g64/model/weights_w4.pt",map_location="cpu",weights_only=True))
    net.eval().cuda()
    scales=v.scale_sequence(load(args.frozen))
    alpha=v.cosine_alpha_bar(1000,"cuda")
    paths,events,detail={},[],[]
    with v.runner.LoggedInputs(net) as hooks:
        check(len(hooks.layers)==55 and all(d.keys()==hooks.layers.keys() for d in scales),"missing sites")
        for i,c in enumerate(cases):
            stem=c["group"],c["slice_index"]
            if stem not in by_slice:
                continue
            rid=c["record_index"]
            if rid not in paths:
                paths[rid]=v.runner.checked_path(args.data_root,volumes[rid],verify_hash=True)
            meta,mask,zf,obs,ref=v.runner.read_case(c,paths[rid])
            v.check_reference(meta,c,prior)
            p=Path(meta["noise_file"])
            check(sha(p)==c["noise_sha256"],"noise file changed")
            bank=np.load(p,allow_pickle=False)
            check(np.array_equal(bank,v.runner.draw_noise(1,1,mask.shape)),"noise mismatch")
            seen=[]
            # Input to call j+1 is post-DC for j. Append the final image separately.
            def capture(module,inputs):
                x,t=inputs
                j=len(seen)
                check(t.item()==v.m4_plan.calls()[j]["t"],"shifted call")
                seen.append(v.runner.m2.complex_image(x).cpu().numpy() if j>=100 else None)
            handle=net.register_forward_pre_hook(capture)
            try:
                result,_=v.sample(net,hooks,scales,plan["policy"],obs.cuda(),mask.cuda(),alpha,
                                  torch.from_numpy(bank).cuda(),[])
            finally:
                handle.remove()
            check(len(seen)==120 and np.array_equal(result.zero_filled.cpu().numpy(),zf)
                  and float(result.scale)==c["acs_scale"], "wrong paired input")
            frames=seen[100:]+[result.image.cpu().numpy()]
            with np.load(old/str(i)/(SOURCE+".npz"),allow_pickle=False) as archive:
                proof=v.verify_output(archive,SOURCE,meta,c,prior,zf,v.runner.digest(obs.numpy()))
                check(np.array_equal(archive["coarse"],frames[0]) and np.array_equal(archive["refined"],frames[-1])
                      and result.trace==proof["trace"], "different replay")
            for j,roi,m,clip in roi_eval.roi_masks(c,ref.shape,ref.shape):
                if j not in by_slice[stem]:
                    continue
                k=(*stem,j)
                check(not clip and m.sum()==roi["pixels"]>0,"bad ROI")
                z=float(lookup["ZF",k]["roi_nmse"])
                values=[float(np.sum((np.abs(img).astype(float)[m]-ref[m])**2)/np.sum(ref[m]**2)) for img in frames]
                check(values[-1]==float(lookup[SOURCE,k]["roi_nmse"])>z,"wrong final NMSE")
                key=dict(exam=stem[0],slice=stem[1],roi=j)
                events.append(dict(**key,**timing(values,z)))
                for call,x in zip(v.m4_plan.calls()[99:],values,strict=True):
                    detail.append(dict(**key,**call,roi_nmse=x,zf=z,delta=x-z,failed=x>z))
            print("Verified trajectories",len(events),"/ 12 ROIs",flush=True)
    check(len(events)==12 and {roi_key(r) for r in events}==failures,"missing trajectories")
    table(args.out/"events.csv",events)
    table(args.out/"post_dc.csv",detail)
    write_json(args.out/"verified.json",dict(slices=11,rois=12,states=252,
               files={p.name:sha(p) for p in args.out.iterdir() if p.suffix in (".csv",".json")}))


if __name__=="__main__":
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    args=v.parse()
    check(args.action in ("prepare","run"),"use prepare or run")
    (endpoints if args.action=="prepare" else replay)(args,*inventory(args))
