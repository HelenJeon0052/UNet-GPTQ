"""Validate M4-2 replay and summarize the frozen cohorts without exporting image data."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from unet_gptq.evaluation import m42, m4_plan
from unet_gptq.evaluation.m42_compare import bootstrap
from unet_gptq.evaluation.paired import check, load, read_csv, sha, table, write_json
from unet_gptq.evaluation.plot_exams import plot

PRIMARY = "C12_minus_mean_R12"
LEGACY = "C12_minus_B1"
COHORTS = ("additional", "pilot8", "pilot_other", "pilot_all", "combined")


def belongs(row, cohort):
    return (cohort == "combined" or row["cohort"] == cohort
            or (cohort == "pilot_all" and row["cohort"].startswith("pilot")))


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def audit(prepared, run, *, partial=False, sigma_arms=None):
    inputs = load(run/"inputs.json")
    check(inputs == load(prepared/"inputs.json") and inputs["cases"] == sha(prepared/"cases.json")
          and inputs["policies"] == sha(prepared/"m42-plan/policies.json"), "wrong run inputs")
    plan = load(prepared/"m42-plan/policies.json")
    arms = m42.verify_plan(plan).copy()
    if "B1" in load(run/"arms.json"):
        arms["B1"] = plan["legacy_B1"]
    if sigma_arms is not None:
        check(arms.keys().isdisjoint(sigma_arms), "sigma would replace an existing arm")
        arms.update(sigma_arms)
    check(load(run/"arms.json") == arms, "different schedules")
    cases = load(prepared/"cases.json")
    output = defaultdict(dict)
    with (run/"replay.jsonl").open() as stream:
        for line in stream:
            if partial and not line.endswith("\n"):
                break
            record = json.loads(line)
            i, name = record["index"], record["policy"]
            check(0 <= i < len(cases) and name in arms and name not in output[i], "duplicate or unknown replay")
            c = cases[i]
            path = run/name/f"{i}.npz"
            check(sha(path) == record["sha256"] and record["replay"] is True and record["sites"] == 55
                  and record["bits"] == arms[name], "invalid archive or replay")
            if not output[i]:
                check(digest(np.load(run/f"{i}.npy", allow_pickle=False)) == c["reference_sha256"],
                      "different reference")
                with np.load(c["w4_npz"], allow_pickle=False) as original:
                    check(digest(original["zero_filled"]) == record["zero_filled"], "different M3 ZF")
            with np.load(path, allow_pickle=False) as data:
                m = json.loads(data["metadata"].item())
                m4_plan.verify_trace(m["trace"])
                check(m["policy"] == name and m["activation_bits_by_call"] == arms[name]
                      and m["observed_sha256"] == record["observed_sha256"]
                      and m["checkpoint_sha256"] == inputs["w4"]
                      and m["source_fp_sha256"] == inputs["fp"]
                      and m["activation_calibration_sha256"] == inputs["calibration"]
                      and m["manifest_sha256"] == inputs["m0"]
                      and m["mask_sha256"] == digest(data["mask"])
                      and all(m[f] == c[f] for f in ("source_sha256", "slice_index", "mask_sha256",
                                                      "noise_sha256", "acs_scale", "reference_sha256"))
                      and (m["seed"],m["split"],m["role"],m["sense_step"],m["coarse_samples"],m["acs_width"])
                      == (1,"val","evaluation",.8,1,24), "metadata mismatch")
                for field in ("coarse", "refined", "zero_filled"):
                    image = data[field]
                    check(digest(image) == record[field] and image.dtype == np.complex64
                          and list(image.shape) == c["annotation_shape"] and np.isfinite(image).all(),
                          "post-DC image mismatch")
                dc = [m["trace"][j]["measured_rel_y"] for j in (99,119)]
                check(all(math.isfinite(x) and x >= 0 for x in dc), "invalid post-DC residual")
            output[i][name] = dict(dc=dc, observed=record["observed_sha256"], zf=record["zero_filled"])
    for arms_done in output.values():
        check(len({(x["observed"],x["zf"]) for x in arms_done.values()}) == 1, "different observation or ZF")
    completed = {i for i in output if output[i].keys() == arms.keys()}
    if not partial:
        check(len(completed) == len(cases), "incomplete replay")
    counts = []
    for cohort in COHORTS:
        ids = [i for i,c in enumerate(cases) if belongs(c,cohort)]
        groups = defaultdict(list)
        for i in ids:
            groups[cases[i]["group"]].append(i)
        counts.append(dict(cohort=cohort, exams=len(groups), slices=len(ids),
                           boxes=sum(len(cases[i]["rois"]) for i in ids),
                           completed_exams=sum(set(g) <= completed for g in groups.values()),
                           completed_slices=len(completed.intersection(ids)),
                           completed_pairs=sum(len(output.get(i,{})) for i in ids), expected_pairs=len(ids)*len(arms)))
    return cases, output, counts


def dc_stats(cases, verified):
    rows = []
    for cohort in COHORTS:
        for j,stage in enumerate(("coarse","refined")):
            groups = defaultdict(list)
            for i,c in enumerate(cases):
                if not belongs(c, cohort):
                    continue
                scores = {name:v["dc"][j] for name,v in verified[i].items()}
                scores["mean_R12"] = fmean(scores[n] for n in m42.CONTROLS)
                groups[c["group"]].append(scores)
            if not groups:
                continue
            for a,b in [("C12","mean_R12"), ("C12","B0"), ("mean_R12","B0"), ("C12","B1")]:
                if b not in scores:
                    continue
                means = [fmean(x[a]-x[b] for x in groups[g]) for g in sorted(groups)]
                lo,hi = bootstrap(means)
                rows.append(dict(cohort=cohort, stage=stage, comparison=a+"_minus_"+b,
                                 exams=len(means), mean=fmean(means), ci_low=lo, ci_high=hi))
    return rows


def stage_stats(run, stage, counts):
    folder = run/(stage+"-stats")
    for path, recorded in load(folder/"inputs.json").items():
        check(sha(Path(path)) == recorded, "score input changed")
    summary = read_csv(folder/"summary.csv")
    failures = read_csv(folder/"failures.csv")
    effects = read_csv(folder/"exams.csv")
    results = []
    for n in counts:
        cohort = n["cohort"]
        group = [r for r in failures if belongs(r, cohort)]
        check(len(group) == n["boxes"], "incomplete failure table")
        for r in summary:
            if r["cohort"] != cohort or r["metric"] != "roi_nmse":
                continue
            check(int(r["n_exams"]) == n["exams"] and int(r["defined"]) == n["boxes"], "incomplete primary metric")
            a,b = r["comparison"].split("_minus_")
            diff = [float(e["delta"]) for e in effects if e["metric"] == "roi_nmse"
                    and e["cohort"] == cohort and e["comparison"] == r["comparison"]]
            check(len(diff) == n["exams"] and math.isclose(fmean(diff),float(r["mean"]),abs_tol=1e-12),
                  "wrong exam weighting")
            flags = Counter((x[a]=="True", x[b]=="True") for x in group)
            results.append(dict(stage=stage, **r, better=sum(d<0 for d in diff), ties=diff.count(0),
                                worse=sum(d>0 for d in diff), both_fail=flags[True,True],
                                candidate_only=flags[True,False], baseline_only=flags[False,True],
                                both_pass=flags[False,False]))
    check(any(r["cohort"]=="additional" and r["comparison"] == PRIMARY for r in results), "missing primary")
    return results


def report(args):
    cases, verified, counts = audit(args.prepared, args.run, partial=args.check_progress)
    print("Verified", counts[-1], flush=True)
    if args.check_progress:
        return
    rows = [r for stage in ("coarse","refined") for r in stage_stats(args.run,stage,counts)]
    dc = dc_stats(cases,verified)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    table(out/"coverage.csv", counts)
    table(out/"effects.csv", rows)
    table(out/"dc.csv", dc)
    write_json(out/"verification.json", dict(replay_sha256=sha(args.run/"replay.jsonl"),
               inputs=load(args.run/"inputs.json"), counts=counts))
    lines = ["# M4-2 검증 결과", "",
             "주 비교는 추가 검사에서 최종 ROI magnitude NMSE의 C12 − 평균 R12다. 음수이면 C12의 오차가 작다.",
             "각 박스에서 대조군 5개의 점수를 먼저 평균하고 검사 안에서 박스별 차이를 평균했다. 검사마다 같은 가중치를 부여했다.",
             "95% 구간은 고정한 대조군 목록에 조건부인 검사 단위 paired bootstrap 결과다. 복원추출 10,000회와 시드 1을 사용했다.", "",
             "| 단계 | 집단 | 비교 | 검사 | 박스 | 평균 차이 | 95% 구간 | 개선·동률·악화 검사 |",
             "|---|---|---|---:|---:|---:|---|---|"]
    for r in rows:
        if r["cohort"] not in ("additional","pilot8","pilot_all","combined") or r["comparison"] not in (
                PRIMARY,"C12_minus_B0","mean_R12_minus_B0",LEGACY):
            continue
        interval = f'[{float(r["ci_low"]):+.6f}, {float(r["ci_high"]):+.6f}]' if r["ci_low"] else "미산출"
        lines.append(f'| {r["stage"]} | {r["cohort"]} | {r["comparison"]} | {r["n_exams"]} | {r["n"]} | '
                     f'{float(r["mean"]):+.6f} | {interval} | {r["better"]}·{r["ties"]}·{r["worse"]} |')
    lines.extend(["", "기존 B1과 C12는 단계별 배정량과 호출 위치가 함께 달라진다. 단일 단계의 인과 효과로 해석할 수 없다.",
                  "파일럿과 추가 검사는 전체에 포함된다. 기존 validation의 탐색적 결과이며 독립 검사 성능은 평가하지 않았다.",
                  "FP32 모사 양자화를 사용했다. 실제 정수 커널 속도나 메모리 절감을 추정하지 않는다.",
                  "", "[적격 및 완료 수](coverage.csv) · [정책별 효과 및 ZF 실패](effects.csv) · [측정 잔차](dc.csv)"])
    with (out/"report.md").open("x") as handle:
        handle.write("\n".join(lines)+"\n")
    for contrast in (PRIMARY,LEGACY):
        if any(r["comparison"]==contrast for r in rows):
            plot(args.run/"refined-stats",contrast,"additional")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-progress", action="store_true")
    args = parser.parse_args()
    if not args.out and not args.check_progress:
        parser.error("provide --out or --check-progress")
    report(args)
