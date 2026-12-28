"""All additional validation slices, followed by the prespecified 146-ROI comparison."""
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from ..paired import check, load, read_csv, sha, table, write_json
from .. import roi_eval
from . import scale_bit as sb, scale_bit_stats as stats
from .scale_bit import ARMS, MIXED, bench, kernel, v


def audit(plan):
    folder = Path(plan["audit"])
    def key(r):
        return r["exam"],int(r["slice"]),int(r["roi"])
    wide, fixed = (read_csv(folder/n) for n in ("wide.csv","frozen_keys.csv"))
    prior = {key(r):(float(r["zf_roi_nmse"]),float(r["w4_roi_nmse"])) for r in wide}
    subset = set(map(key,fixed))
    check(len(prior)==len(wide)==340 and len(subset)==len(fixed)==146
          and subset=={k for k,(z,w) in prior.items() if w<=z}, "invalid frozen denominator")
    return prior, subset


def inputs(plan):
    cases = [c for c in load(Path(plan["cases"])) if c["cohort"]=="additional"]
    volumes = [x for x in load(Path(plan["manifest"]))["volumes"] if x["split"]=="val"]
    check(len(cases)==len({(c["group"],c["slice_index"]) for c in cases})==131, "slice coverage")
    paths = {}
    for i,c in enumerate(cases):
        rid = c["record_index"]
        if rid not in paths:
            paths[rid] = v.runner.checked_path(Path(plan["data_root"]),volumes[rid],verify_hash=True)
        meta, mask, zf, obs, ref = v.runner.read_case(c,paths[rid])
        v.check_reference(meta,c,plan)
        check(c["source_sha256"]==volumes[rid]["sha256"] and meta["noise_sha256"]==sha(Path(meta["noise_file"])),
              "input drift")
        noise = np.load(meta["noise_file"],allow_pickle=False)
        check(np.array_equal(noise,v.runner.draw_noise(1,1,mask.shape)), "non-replayable noise")
        yield i,c,ref,zf,obs,mask,torch.from_numpy(noise)


def scores(c, ref, zf, images, prior, fixed):
    w,_,_,zero = roi_eval.load_npz(c["w4_npz"],raw_zf=True)
    check(np.array_equal(zero,zf), "different ZF")
    data = {n:np.abs(x).astype(float) for n,x in images.items()}
    check(all(x.shape==ref.shape and np.isfinite(x).all() for x in data.values()), "invalid image")
    _, maps = roi_eval.ssim_maps(ref,data)
    base = np.abs(zf).astype(float)
    for j,box,mask,clipped in roi_eval.roi_masks(c,ref.shape,ref.shape):
        key = c["group"],c["slice_index"],j
        energy = np.sum(ref[mask]**2)
        check(not clipped and mask.sum()==box["pixels"]>0 and energy>0, "invalid ROI")
        def nmse(x):
            return float(np.sum((x[mask]-ref[mask])**2)/energy)
        z,reference = nmse(base),nmse(w)
        check(prior.pop(key)==(z,reference) and (reference<=z)==(key in fixed), "W4/ZF drift")
        center = roi_eval.valid_centers(mask)
        for name,x in data.items():
            ssim = roi_eval.mean_ssim(maps[name],center)
            if ssim is not None and not np.isfinite(ssim):
                ssim = None
            value = nmse(x)
            yield dict(exam=key[0],slice=key[1],roi=j,policy=name,fixed=key in fixed,
                       zf=z,w4=reference,nmse=value,ssim=ssim,
                       failed=stats.classify(value,z) if key in fixed else None)


def archive(path, proof, shape, generate):
    if not path.exists():
        check(generate is not None, "missing required prior reconstruction")
        x = generate()
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez(stream,refined=x,proof=json.dumps(proof,sort_keys=True),digest=v.runner.digest(x))
        tmp.replace(path)
    with np.load(path,allow_pickle=False) as bundle:
        x = bundle["refined"]
        check(json.loads(bundle["proof"].item())==proof and bundle["digest"].item()==v.runner.digest(x)
              and x.dtype==np.complex64 and x.shape==shape and np.isfinite(x).all(),"invalid integer output")
        return x


def reconstruct(root, plan, mixed, experiment):
    prior,fixed = audit(plan)
    policies = MIXED if mixed else ARMS
    selectors = {mode:sb.selector(plan,mode) for mode in {plan["arms"][n]["scale_id"] for n in policies}}
    net = sb.model(plan)
    policy,layers = kernel.install(net,sb.grids(plan),selectors["S2"])
    alpha = v.cosine_alpha_bar(1000,"cuda")
    rows,files = [],{}
    for i,c,ref,zf,obs,mask,noise in inputs(plan):
        folder = root/"images"/str(i)
        folder.mkdir(parents=True,exist_ok=True)
        observed = v.runner.digest(obs.numpy())
        options = dict(acs_width=24,alpha_bar=alpha,samples=1,sense_step=.8,noise=noise.cuda(),diagnostics=False)
        pair = obs.cuda(),mask.cuda()
        images = {}
        for name in policies:
            arm = plan["arms"][name]
            s = selectors[arm["scale_id"]]
            path = folder/(name+".npz")
            proof = dict(experiment=experiment,arm=arm,policy=name,observed=observed,
                         mask=c["mask_sha256"],noise=c["noise_sha256"],zf=v.runner.digest(zf),
                         reference=c["reference_sha256"],source=c["source_sha256"],slice=c["slice_index"],
                         w4=c["w4_npz_sha256"],lookups=6600,calls=120,cache=False,kernel=plan["kernel"])

            def generate():
                for n,layer in layers.items():
                    layer.scales = kernel.ScaleLookup(s,n)
                result,log = kernel.trajectory(net,policy,s,arm["bits"],pair,options,trace=True)
                s.validate(log,arm["bits"])
                v.m4_plan.verify_trace(result.trace)
                check(float(result.scale)==c["acs_scale"] and np.array_equal(result.zero_filled.cpu().numpy(),zf),
                      "replay ZF or ACS drift")
                x = result.image.cpu().numpy()
                check(np.isfinite(x).all(),"nonfinite output")
                return x

            reuse = mixed and name==MIXED[-1]
            images[name] = archive(path,proof,zf.shape,None if reuse else generate)
            files[str(path.relative_to(root))] = sha(path)
        rows.extend(scores(c,ref,zf,images,prior,fixed))
        print("Verified slices",i+1,"of 131",flush=True)
    check(not prior and len(files)==131*len(policies) and len(rows)==340*len(policies)
          and sum(r["fixed"] for r in rows)==146*len(policies), "incomplete ROI results")
    return stats.summarize(rows,mixed),files


def report(outputs, mixed):
    headings = ["# M4-4 · "+("혼합 정책 정수 복원" if mixed else "스케일과 비트 정수 복원"),
                "", "일반 100k GPTQ W4, 55개 층, K=1, 120회 전체 복원. 추가 검증 15검사 131장 340개 ROI를 사용했다.",
                "최종 DC 후 W4가 ZF 이하인 9검사 146개에서만 정책 NMSE가 ZF를 초과하면 추가 실패로 셌다.",
                "동률은 통과다. 집계 평균은 검사별 동일 가중이고, pooled는 ROI별 동일 가중이다.",
                "구간은 검사 단위로 짝을 유지한 10,000회 백분위 재표집 결과다. 독립 시험이나 다중 비교 보정은 수행하지 않았다.",
                "S2_A8은 AllA8이고 S2-Sigma8은 Sigma8이다. SSIM은 비교 정책 모두에서 계산 가능한 위치만 반영했다.",
                "", "|정책|지표|검사|ROI|검사 평균|pooled|실패 수|","|---|---|---:|---:|---:|---:|---:|"]
    def fmt(x):
        return "—" if x is None else f"{x:.7g}"
    for r in outputs["summary"]:
        headings.append(f"|{r['policy']}|{r['metric']}|{r['exams']}|{r['rois']}|{fmt(r['mean'])}|"
                        f"{fmt(r['pooled'])}|{fmt(r['failures'])}|")
    headings += ["","|후보|대조|둘 다 통과|추가 실패|회복|둘 다 실패|","|---|---|---:|---:|---:|---:|"]
    for r in outputs["transitions"]:
        headings.append("|"+"|".join(str(r[k]) for k in ("candidate","baseline","both_pass","new_fail",
                                                         "recovered","both_fail"))+"|")
    if not mixed:
        headings += ["","A=S0_A4, B=S0_A8, C=S2_A4, D=S2_A8. 두 스케일 정책은 Coarse에서만 다르다.",
                     "성능은 별도 4장의 장별 6블록 중앙값을 평균했다. 메모리는 PyTorch의 최대 바이트다.",
                     "성능 구간은 블록 내 차이를 먼저 구한 뒤 장별 중앙값 4개를 재표집한 탐색적 구간이다.",
                     "정수 커널은 INT8 내적과 INT32 누산을 사용한다. 장치 전체 VRAM은 측정하지 않았다.",
                     "", "|정책|초/장|장간 IQR|최대 allocated|최대 reserved|","|---|---:|---:|---:|---:|"]
        for r in outputs["cost_summary"]:
            headings.append("|"+"|".join(str(r[k]) for k in ("policy","mean","iqr","peak_allocated","peak_reserved"))+"|")
    headings += ["","|지표|후보 − 대조 또는 상호작용|표본 수|차이|95% 하한|95% 상한|","|---|---|---:|---:|---:|---:|"]
    for r in outputs["effects"]:
        headings.append(f"|{r['metric']}|{r['contrast']}|{r['n']}|{fmt(r['estimate'])}|{fmt(r['lo'])}|{fmt(r['hi'])}|")
    return "\n".join(headings)+"\n"


def run(root):
    plan = sb.checked(root)
    sb.verify_files(load(root/"diagnostics.json"),root)
    check(bench.environment()==load(root/"environment.json"),"different CUDA environment")
    sources = [root/"plan.json",root/"diagnostics.json",Path(__file__),Path(stats.__file__)]
    contract = root/"roi_contract.json"
    if not contract.exists():
        write_json(contract,{str(p):sha(p) for p in sources})
    sb.verify_files(load(contract))
    fingerprint = sha(contract)
    for mixed,label in ((False,"factorial"),(True,"mixed")):
        folder = root/label
        if folder.exists():
            evidence = load(folder/"verified.json")
            check(evidence["contract"]==fingerprint,"resume contract changed")
            sb.verify_files(evidence["files"],folder)
            sb.verify_files(evidence["images"],root)
            continue
        costs = {} if mixed else stats.timing(root)
        outputs,images = reconstruct(root,plan,mixed,fingerprint)
        if mixed:
            original = load(root/"factorial/verified.json")["images"]
            shared = original.keys() & images.keys()
            check(len(shared)==131 and all(k.endswith("/S2_A8.npz") and original[k]==images[k] for k in shared),
                  "wrong AllA8 reuse")
        else:
            outputs["effects"].extend(dict(**r,rois=None,count_delta=None,pooled_delta=None)
                                      for r in costs.pop("cost_effects"))
            outputs.update(costs)
        tmp = Path(tempfile.mkdtemp(dir=root,prefix=label+"-"))
        for name,rows in outputs.items():
            table(tmp/(name+".csv"),rows)
        (tmp/"report.md").write_text(report(outputs,mixed))
        write_json(tmp/"verified.json",dict(contract=fingerprint,images=images,
                   files={p.name:sha(p) for p in tmp.iterdir()},slices=131,exams=15,roi=340,
                   fixed_exams=9,fixed_roi=146,generated=262 if mixed else 524,reused=131 if mixed else 0))
        tmp.rename(folder)
        print(label,"verified",len(images),"paired integer outputs",flush=True)


if __name__=="__main__":
    os.umask(0o077)
    root = Path(sys.argv[1])
    with torch.inference_mode(), (root/"runner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
