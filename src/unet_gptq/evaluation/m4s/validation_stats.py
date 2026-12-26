"""Paired final-DC ROI scores for S2 with fixed stage-matched random controls."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from .. import m42_compare, m42_runner as runner, roi_eval
from ..paired import check, load, read_csv, sha, table, write_json
from .validation import TARGETS, check_reference, verify_output

METRICS = ("roi_nmse", "roi_ssim", "failed")
RANDOM = {k: "Random-"+str(n)+"+"+str(12-n) for k, n in zip(TARGETS, (12, 6, 3, 2), strict=True)}


def measure(ref, images, masks):
    check(all(x.shape == ref.shape and np.isfinite(x).all() for x in images.values()), "invalid image")
    _, maps = roi_eval.ssim_maps(ref, images)
    for j, roi, mask, clipped in masks:
        check(not clipped and mask.sum() == roi["pixels"] > 0, "changed ROI")
        energy = np.sum(ref[mask]**2)
        check(energy > 0, "empty ROI")
        center = roi_eval.valid_centers(mask)
        values = {}
        for n, x in images.items():
            nmse = float(np.sum((x[mask]-ref[mask])**2)/energy)
            ssim = roi_eval.mean_ssim(maps[n], center)
            check(ssim is not None and np.isfinite([nmse, ssim]).all(), "invalid ROI metric")
            values[n] = dict(roi_nmse=nmse, roi_ssim=ssim)
        yield j, values


def legacy_inputs(args):
    folder = getattr(args, "legacy", None)
    if not folder:
        return None
    audit = load(args.root/"audit/manifest.json")
    check(sha(folder/"replay.jsonl") == audit["replay"]
          and load(folder/"inputs.json") == load(args.prepared/"inputs.json"), "wrong old run")
    records = {}
    for line in (folder/"replay.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = r["index"], r["policy"]
        check(key not in records, "duplicate evidence")
        records[key] = r
    indices = {(c["source_sha256"], c["slice_index"]): i
               for i, c in enumerate(load(args.prepared/"cases.json"))}
    return records, indices


def old_images(folder, legacy, case, meta, zf, observed, plan):
    records, indices = legacy
    i = indices[case["source_sha256"], case["slice_index"]]
    result = {}
    for policy, name in (("B0", "S2-B0"), ("C12", "S2-C12-old")):
        r = records[i, policy]
        p = folder/policy/f"{i}.npz"
        check(sha(p) == r["sha256"] and r["replay"] and r["sites"] == 55
              and r["observed_sha256"] == observed and r["bits"] == plan["arms"][name], "old replay mismatch")
        x, m, info, zero = roi_eval.load_npz(p, raw_zf=True)
        check(info["policy"] == policy and info["activation_bits_by_call"] == r["bits"]
              and info["activation_calibration_sha256"] == plan["provenance"]["sources"]["calibration"]
              and info["checkpoint_sha256"] == meta["checkpoint_sha256"]
              and all(meta[k] == info[k] for k in roi_eval.PAIR_KEYS)
              and info["reference_sha256"] == case["reference_sha256"]
              and runner.digest(m) == case["mask_sha256"] and np.array_equal(zf, zero), "old pair mismatch")
        result["Legacy-"+policy] = x
    return result


def rows(args, plan, cases, *, limit=None):
    def key(r):
        return r["exam"], int(r["slice"]), int(r["roi"])
    audit = args.root/"audit"
    fixed = {key(r) for r in read_csv(audit/"frozen_keys.csv")}
    wide = {key(r): r for r in read_csv(audit/"wide.csv")}
    legacy = legacy_inputs(args)
    for i, case in enumerate(cases[:limit]):
        root = args.out/str(i)
        ref = np.load(root/"ref.npy", allow_pickle=False)
        check(runner.digest(ref) == case["reference_sha256"] and sha(Path(case["w4_npz"])) == case["w4_npz_sha256"],
              "changed reference")
        x, mask, meta, zf = roi_eval.load_npz(case["w4_npz"], raw_zf=True)
        check_reference(meta, case, plan)
        check(runner.digest(mask) == case["mask_sha256"], "mask mismatch")
        images = {"Reference": x, "ZF": np.abs(zf).astype(float)}
        observed = None
        for name in plan["arms"]:
            with np.load(root/(name+".npz"), allow_pickle=False) as z:
                evidence = verify_output(z, name, meta, case, plan, zf, observed)
                check(i != 0 or evidence["full_repeat"], "missing first-slice repeat")
                observed = evidence["observed"]
                images[name] = np.abs(z["refined"]).astype(float)
        if legacy:
            images.update(old_images(args.legacy, legacy, case, meta, zf, observed, plan))
        masks = roi_eval.roi_masks(case, ref.shape, ref.shape)
        for j, values in measure(ref, images, masks):
            k = case["group"], case["slice_index"], j
            prior = wide.pop(k)
            z, w = values["ZF"]["roi_nmse"], values["Reference"]["roi_nmse"]
            check(z == float(prior["zf_roi_nmse"]) and w == float(prior["w4_roi_nmse"])
                  and (w <= z) == (k in fixed), "changed W4 denominator")
            for scores in values.values():
                scores["failed"] = int(scores["roi_nmse"] > z)
            for target, controls in plan["controls"].items():
                vals = [values[plan["canonical"][n]] for n in controls]
                values[RANDOM[target]] = {m: fmean(v[m] for v in vals) for m in METRICS}
            for name, scores in values.items():
                yield dict(exam=k[0], slice=k[1], roi=k[2], frozen=k in fixed, policy=name, **scores,
                           mean_score_failed=int(scores["roi_nmse"] > z))
    check(limit is not None or not wide, "missing ROI")


def contrasts(names):
    pairs = [(n, "Reference") for n in names if n != "Reference"]
    for target, control in RANDOM.items():
        pairs.extend([(target, control), (target, "S2-B0"), (control, "S2-B0")])
        if target != "S2-C12-old":
            pairs.append((target, "S2-C12-old"))
    pairs.extend([("S2-C12-Norm", "S2-C12-L2"), ("S2-Sigma8", "S2-C12-L2"),
                  ("S2-Sigma8", "S2-C12-Norm")])
    if "Legacy-B0" in names:
        pairs.extend([("S2-B0", "Legacy-B0"), ("S2-C12-old", "Legacy-C12")])
    return pairs


def summarize(data):
    by_policy = defaultdict(dict)
    for r in data:
        key = r["exam"], r["slice"], r["roi"]
        group = by_policy[r["policy"]]
        check(key not in group, "duplicate ROI")
        group[key] = r
    base = by_policy["Reference"]
    keys = sorted(base)
    fixed = [k for k in keys if base[k]["frozen"]]
    check((len(keys), len({k[0] for k in keys}), len(fixed), len({k[0] for k in fixed})) == (340, 15, 146, 9)
          and all(g.keys() == base.keys() for g in by_policy.values()), "unpaired cohort")
    summary, comparisons, exams = [], [], []
    for metric in METRICS:
        subset = fixed if metric == "failed" else keys
        labels = sorted({k[0] for k in subset})
        means = {}
        for n, group in by_policy.items():
            vals = [group[k][metric] for k in subset]
            means[n] = np.array([fmean(group[k][metric] for k in subset if k[0] == e) for e in labels])
            lo, hi = m42_compare.bootstrap(means[n])
            summary.append(dict(policy=n, metric=metric, exams=len(labels), rois=len(subset),
                                mean=means[n].mean(), lo=lo, hi=hi, pooled=fmean(vals),
                                failed=sum(vals) if metric == "failed" else None,
                                mean_score_failed=sum(group[k]["mean_score_failed"] for k in subset)
                                if metric == "failed" else None))
        for a, b in contrasts(by_policy):
            delta = means[a]-means[b]
            lo, hi = m42_compare.bootstrap(delta)
            identity = dict(a=a, b=b, metric=metric)
            comparisons.append(dict(**identity, exams=len(labels), rois=len(subset), delta=delta.mean(),
                                    lo=lo, hi=hi, lower=int(sum(delta < 0)), tied=int(sum(delta == 0)),
                                    higher=int(sum(delta > 0))))
            exams.extend(dict(**identity, exam=e, delta=d) for e, d in zip(labels, delta))
    return summary, comparisons, exams


def score(args, plan, cases):
    data = list(rows(args, plan, cases))
    summary, comparisons, exams = summarize(data)
    dest = args.out/("results-with-legacy" if getattr(args, "legacy", None) else "results")
    dest.mkdir()
    for name, records in (("roi", data), ("summary", summary), ("paired", comparisons), ("exam_deltas", exams)):
        table(dest/(name+".csv"), records)
    write_json(dest/"verification.json", dict(plan=sha(args.out/"plan.json"), code=sha(Path(__file__)),
               files={p.name:sha(p) for p in dest.iterdir()}, paired_repeats=10000, seed=1,
               validation_exams=15, slices=131, rois=340, frozen_rois=146, frozen_exams=9,
               control_failure="mean of per-seed indicators; mean_score_failed separately"))
    print("Verified all paired scores", flush=True)


def report(dest):
    summaries = {(r["policy"], r["metric"]): r for r in read_csv(dest/"summary.csv")}
    deltas = {(r["a"], r["b"], r["metric"]): r for r in read_csv(dest/"paired.csv")}
    lines = ["# M4-2 · S2 정밀도 정책의 추가 검증 결과", "",
             "추가 validation 15검사 131슬라이스 340개 ROI의 최종 DC 후 결과다. 동결한 일반 100k GPTQ W4와 "
             "S2 스케일을 사용했다. 독립 test와 파일럿은 제외했다. Reference는 활성값 추가 양자화가 없는 W4 FP32다.",
             "", "## 정책별 점수", "",
             "검사 안에서 ROI별 값을 평균한 뒤 검사에 동일한 가중치를 줬다. SSIM은 영상 전체의 7×7 창에서 "
             "ROI 안에 중심이 있는 유효 위치를 평균했다. 실패는 W4 NMSE ≤ ZF인 9검사 146개 ROI에서 정책 NMSE > ZF로 정의했다.",
             "", "| 정책 | ROI NMSE ↓ | ROI SSIM ↑ | 실패 수 / 146 | 실패율 · ROI | 실패율 · 검사 |",
             "|---|---:|---:|---:|---:|---:|"]
    names = ["Reference", "ZF", "S2-B0", *TARGETS, *RANDOM.values()]
    if ("Legacy-B0", "roi_nmse") in summaries:
        names.extend(["Legacy-B0", "Legacy-C12"])
    for n in names:
        x, y, z = [summaries[n, m] for m in METRICS]
        lines.append(f"| {n} | {float(x['mean']):.6f} | {float(y['mean']):.6f} | "
                     f"{float(z['failed']):g} | {float(z['pooled']):.2%} | {float(z['mean']):.2%} |")
    lines.extend(["", "각 무작위 대조군은 Coarse+Refine 호출 수를 맞춘 시드 101~105의 평균이다. "
                  "실패 수는 각 시드별 실패 건수의 평균이라 소수일 수 있다. 평균 NMSE로 판정한 실패 수는 summary.csv에 분리했다.",
                  "", "## 검사 단위 짝 차이와 95% 구간", "",
                  "앞 정책에서 뒤 정책을 뺐다. NMSE와 실패율이 낮고 SSIM이 높을수록 좋다. "
                  "검사별 차이를 NumPy default_rng(1)로 10,000회 복원추출하고 2.5·97.5백분위를 구했다. "
                  "대조군 시드는 ROI별로 먼저 평균했다. 반복 시드는 독립 검사로 세지 않았다.",
                  "", "| 비교 | NMSE 차이 [95% 구간] | SSIM 차이 [95% 구간] | 실패율 차이 [%p] |",
                  "|---|---:|---:|---:|"])
    def interval(a, b, m):
        row = deltas[a,b,m]
        vals = [float(row[k])*(100 if m == "failed" else 1) for k in ("delta", "lo", "hi")]
        return "{:+.5f} [{:+.5f}, {:+.5f}]".format(*vals)
    for a, b, m in deltas:
        if m == METRICS[0] and a in names and b in names:
            lines.append(f"| {a} − {b} | " + " | ".join(interval(a, b, k) for k in METRICS) + " |")
    lines.extend(["", "## 해석 범위", "",
                  "Squared L2와 Relative L2의 Top-12는 같은 호출이다. 세 Sigma 산식도 모두 Bin 8이다. "
                  "각각 한 번만 집계했다. 단계별 무작위 대조는 각 정책과 같은 단계별 호출 수를 사용한다. "
                  "Sigma8의 대조는 단계 수를 맞춘 무작위 호출이며 구간 단위 추출이 아니다.",
                  "", "기존 자료에서 선정한 가설을 같은 validation에서 검토했다. 구간은 고정한 시드 및 대상 검사에 대한 "
                  "탐색적 비교이며 다중비교 보정은 적용하지 않았다. 146개 하위집단의 실패율은 전체 ROI 성능과 분리한다."])
    with (dest/"report.md").open("x") as f:
        f.write("\n".join(lines)+"\n")


if __name__ == "__main__":
    import os
    from .validation import parse, prepare
    os.umask(0o077)
    args = parse()
    check(args.action == "score", "score only")
    args.legacy = Path(os.environ["M42_LEGACY_RECON"])
    plan, cases, _ = prepare(args)
    check(plan == load(args.out/"plan.json"), "different experiment")
    score(args, plan, cases)
    report(args.out/"results-with-legacy")
