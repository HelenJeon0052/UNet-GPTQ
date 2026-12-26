"""Paired M4-2 sigma analysis on fully verified, post-DC archives only."""
from statistics import fmean
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from . import m4_plan, m42, m42_compare, m42_report, paired, roi_eval
from .m42_sigma import CONTROLS, SIGMA
from .paired import check, load, sha, table, write_json
from ..quantization.activation import BACKEND

PRIMARY = "P4_minus_mean_P6"
SHOW = (PRIMARY, "P4_minus_C12", "P4_minus_W4", m42_report.PRIMARY, m42_report.LEGACY)


def contrasts():
    yield "P4", "mean_P6"
    yield "C12", "mean_R12"
    yield "C12", "B1"
    yield "P4", "C12"
    for name in ("P4", "mean_P6", "C12", "mean_R12"):
        yield name, "B0"
    for name in (*SIGMA, "mean_P6", "C12", "mean_R12", "B0", "B1", *m42.CONTROLS):
        yield name, "W4"
    for name in CONTROLS:
        yield "P4", name
    for name in m42.CONTROLS:
        yield "C12", name
        yield name, "B0"


def paired_deltas(base, values, metric):
    """Average the five scores for the same box or slice, never five output images."""
    means = dict(values)
    for name, controls in (("mean_P6", CONTROLS), ("mean_R12", m42.CONTROLS)):
        means[name] = {k: None if None in (xs := [values[c][k] for c in controls]) else fmean(xs)
                       for k in values[controls[0]]}
    check(all(v[metric] is not None and np.isfinite(v[metric]) for v in means.values()),
          "missing primary score")
    flags = {k: v[metric] > means["ZF"][metric] for k, v in means.items() if k != "ZF"}
    failure = dict(**base, **flags, P6_seed_failures=sum(flags[k] for k in CONTROLS),
                   R12_seed_failures=sum(flags[k] for k in m42.CONTROLS))
    rows = []
    for a, b in contrasts():
        row = dict(**base, comparison=a+"_minus_"+b)
        for k, x in means[a].items():
            y = means[b][k]
            row["candidate_"+k] = x
            row["baseline_"+k] = y
            row["delta_"+k] = None if None in (x, y) else x-y
        rows.append(row)
    return rows, failure


def measures(ref, images, masks, dc):
    """Mirror roi_eval's full-grid SSIM, background ring and gradient conventions."""
    _, maps = roi_eval.ssim_maps(ref, images)
    energy = float(np.sum(ref**2))
    check(energy > 0 and np.isfinite(energy), "invalid reference energy")
    global_scores = {
        k: dict(magnitude_nmse=float(np.sum((x-ref)**2)/energy),
                magnitude_ssim=roi_eval.mean_ssim(maps[k]), dc_residual=dc.get(k))
        for k, x in images.items()}
    yield "", global_scores
    union = np.logical_or.reduce([m for _, _, m, _ in masks])
    for j, roi, m, clipped in masks:
        check(not clipped and m.sum() == roi["pixels"] > 0, "wrong ROI")
        bg = binary_dilation(m, iterations=5) & ~binary_dilation(m, iterations=1) & ~union
        bg &= ref > .05 * ref.max()
        yield j, {k: roi_eval.metrics(x, ref, m, bg, score_map=maps[k]) for k, x in images.items()}


def read_slice(run, i, c, stage, arms, verified):
    ref = np.load(run/f"{i}.npy", allow_pickle=False)
    check(m42_report.digest(ref) == c["reference_sha256"] and np.isfinite(ref).all()
          and ref.shape == tuple(c["annotation_shape"]) and np.isrealobj(ref) and (ref >= 0).all(),
          "wrong reference")
    check(sha(Path(c["w4_npz"])) == c["w4_npz_sha256"], "M3 archive changed")
    original, mask, meta, zf = roi_eval.load_npz(dict(npz=c["w4_npz"], image_key=stage), raw_zf=True)
    check("activation_bits_by_call" not in meta and meta["precision"] == "gptq_w4"
          and m42_report.digest(mask) == c["mask_sha256"], "invalid W4-ref")
    m4_plan.verify_trace(meta["trace"])
    images = {"ZF": np.abs(zf).astype(float), "W4": original}
    j = int(stage == "refined")
    dc = {"W4": meta["trace"][(99, 119)[j]]["measured_rel_y"]}
    for name, bits in arms.items():
        x, m, current, z = roi_eval.load_npz(dict(npz=run/name/f"{i}.npz", image_key=stage), raw_zf=True)
        check(all(meta.get(k) is not None and current.get(k) == meta[k] for k in roi_eval.PAIR_KEYS)
              and current["checkpoint_sha256"] == meta["checkpoint_sha256"]
              and current["execution_path"] == BACKEND and current["activation_bits_by_call"] == bits
              and np.array_equal(mask, m) and np.array_equal(zf, z), "failed W4 pairing")
        images[name] = x
        dc[name] = verified[i][name]["dc"][j]
    check(all(np.isfinite(v) for v in dc.values()), "nonfinite DC metric")
    check(all(x.shape == ref.shape and np.isfinite(x).all() for x in images.values()), "invalid image")
    masks = roi_eval.roi_masks(c, ref.shape, ref.shape)
    return measures(ref, images, masks, dc)


def stage_scores(run, folder, cases, stage, arms, verified):
    boxes, slices, failures, slice_failures = [], [], [], []
    for i, c in enumerate(cases):
        for roi, values in read_slice(run, i, c, stage, arms, verified):
            base = dict(exam=c["group"], slice=i, cohort=c["cohort"], roi=roi)
            rows, flags = paired_deltas(base, values, "magnitude_nmse" if roi == "" else "roi_nmse")
            if roi == "":
                slices.extend(rows)
                slice_failures.append(flags)
            else:
                boxes.extend(rows)
                failures.append(flags)
    check(len(failures) == sum(len(c["rois"]) for c in cases) and len(slice_failures) == len(cases),
          "missing validation scores")
    exams, summary = m42_compare.summarize(boxes+slices)
    folder.mkdir()
    for name, rows in (("boxes", boxes), ("slices", slices), ("failures", failures),
                       ("slice_failures", slice_failures), ("exams", exams), ("summary", summary)):
        table(folder/(name+".csv"), rows)
    write_json(folder/"inputs.json", {str(run/f): sha(run/f)
                                    for f in ("inputs.json", "arms.json", "extension.json", "replay.jsonl")})
    return {(r["comparison"], r["slice"], r["roi"]): r["delta_roi_nmse"] for r in boxes}


def additional_failures(folder, counts, stage):
    """Activation-induced failures use the W4 reference among ZF passes only."""
    rows = paired.read_csv(folder/"failures.csv")
    for n in counts:
        group = [r for r in rows if m42_report.belongs(r, n["cohort"])]
        eligible = [r for r in group if r["W4"] == "False"]
        for policy in (*SIGMA, "mean_P6", "C12", "mean_R12", "B0", "B1", *m42.CONTROLS):
            new = sum(r[policy] == "True" for r in eligible)
            yield dict(stage=stage, cohort=n["cohort"], policy=policy, total=len(group),
                       w4_pass=len(eligible), activation_only=new,
                       rate=new/len(eligible) if eligible else None)


def evaluate(run, out, cases, arms, verified, counts):
    check(set(arms) == set(SIGMA) | set(m42.build_bits()) | {"B1"}
          and all(verified[i].keys() == arms.keys() for i in range(len(cases))),
          "incomplete validation, no inference")
    out.mkdir(parents=True)
    effects, failures, by_stage = [], [], {}
    for stage in ("coarse", "refined"):
        print("Scoring", stage, flush=True)
        folder = out/(stage+"-stats")
        by_stage[stage] = stage_scores(run, folder, cases, stage, arms, verified)
        effects.extend(m42_report.stage_stats(out, stage, counts))
        failures.extend(additional_failures(folder, counts, stage))
    check(by_stage["coarse"].keys() == by_stage["refined"].keys(), "different stage samples")
    table(out/"directions.csv", [
        dict(comparison=k[0], case=k[1], roi=k[2], coarse=v, refined=by_stage["refined"][k],
             sign_change=np.sign(v) != np.sign(by_stage["refined"][k]))
        for k, v in by_stage["coarse"].items()])
    table(out/"coverage.csv", counts)
    table(out/"effects.csv", effects)
    table(out/"activation_failures.csv", failures)
    primary = [r for r in effects if r["stage"] == "refined" and r["cohort"] == "additional"
               and r["comparison"] == PRIMARY]
    check(len(primary) == 1 and int(primary[0]["n_exams"]) == 15 and int(primary[0]["n"]) == 340,
          "incomplete additional cohort")
    sensitivity_checks(run, out, cases, arms)
    lines = ["# M4-2 · Sigma 정책 검증", "",
             "주 비교는 추가 15검사의 최종 ROI NMSE에서 P4 − 평균 P6이다. 음수이면 P4의 오차가 작다.",
             "박스별로 고정된 5개 대조군을 평균하고 검사 안에서 박스를 평균한 뒤 검사마다 동일한 가중치를 주었다.",
             "구간은 검사 단위 paired bootstrap 10,000회와 seed 1을 사용했다. 대조군 seed는 별도 표본으로 세지 않았다.", "",
             "| 단계 | 집단 | 비교 | 검사 | 박스 | 평균 차이 | 95% 구간 | 개선·동률·악화 |",
             "|---|---|---|---:|---:|---:|---|---|"]
    for r in effects:
        if r["comparison"] not in SHOW or r["cohort"] not in ("additional", "pilot_all", "combined"):
            continue
        ci = f'[{float(r["ci_low"]):+.6g}, {float(r["ci_high"]):+.6g}]' if r["ci_low"] else "미산출"
        lines.append(f'| {r["stage"]} | {r["cohort"]} | {r["comparison"]} | {r["n_exams"]} | {r["n"]} | '
                     f'{float(r["mean"]):+.6g} | {ci} | {r["better"]}·{r["ties"]}·{r["worse"]} |')
    lines.extend(["", "P2와 P4는 동일하다. P6 중 한 정책은 Refine에 10회를 사용하므로 단계 배분의 영향이 포함된다.",
                  "파일럿과 추가 검사 모두 기존 validation에 속한다. FP32 모사 실험이며 실행 비용이나 임상 성능을 평가하지 않았다.",
                  "", "[W4 기준 추가 실패](activation_failures.csv) · [효과와 ZF 실패](effects.csv) · "
                  "[최종 영상·ROI·DC 지표](refined-stats/summary.csv) · [평가 수](coverage.csv) · [검사 동일 가중 평균](roi_means.csv) · [민감도 점검](sensitivity.csv)"])
    (out/"report.md").write_text("\n".join(lines)+"\n")
    write_json(out/"verification.json", dict(replay=sha(run/"replay.jsonl"), scores=primary,
               inputs=load(run/"inputs.json"), extension=load(run/"extension.json"), counts=counts))
    print("Completed", out/"report.md", flush=True)


def sensitivity_checks(run, out, cases, arms):
    """Recompute final ROI NMSE and ZF failures directly, with no SSIM or stage summaries."""
    from collections import defaultdict

    files = out/"refined-stats"
    flags = {(int(r["slice"]), int(r["roi"])): r for r in paired.read_csv(files/"failures.csv")}
    expected = {(r["comparison"], r["cohort"]): r for r in paired.read_csv(out/"effects.csv")
                if r["stage"] == "refined"}
    coarse_only = [name for name in CONTROLS if arms[name][100:] == [4]*20]
    check(len(coarse_only) == 4, "unexpected number of coarse-only controls")
    grouped = defaultdict(lambda: defaultdict(list))
    for i, case in enumerate(cases):
        ref = np.load(run/f"{i}.npy", allow_pickle=False)
        masks = roi_eval.roi_masks(case, ref.shape, ref.shape)
        values = {}
        for name in ("W4", *arms):
            path = case["w4_npz"] if name == "W4" else run/name/f"{i}.npz"
            with np.load(path, allow_pickle=False) as bundle:
                values[name] = np.abs(bundle["refined"]).astype(float)
                if name == "W4":
                    values["ZF"] = np.abs(bundle["zero_filled"]).astype(float)
        for j, _, m, _ in masks:
            scores = {name: np.sum((x[m]-ref[m])**2)/np.sum(ref[m]**2) for name, x in values.items()}
            scores["mean_P6"] = fmean(scores[name] for name in CONTROLS)
            scores["mean_R12"] = fmean(scores[name] for name in m42.CONTROLS)
            checked = flags.pop((i, j))
            check(all(checked[name] == str(bool(value > scores["ZF"]))
                      for name, value in scores.items() if name != "ZF"), "ZF mismatch")
            scores["coarse_only_P6"] = fmean(scores[name] for name in coarse_only)
            cohort = "additional" if case["cohort"] == "additional" else "pilot_all"
            for key in (cohort, "combined"):
                grouped[key][case["group"]].append(scores)
    check(not flags, "extra failure rows")
    means, checks = [], []
    for cohort, exams in grouped.items():
        by_arm = {}
        for name in scores:
            by_arm[name] = np.array([fmean(row[name] for row in exams[g]) for g in sorted(exams)])
            means.append(dict(cohort=cohort, policy=name, exams=len(exams),
                              roi_nmse=by_arm[name].mean()))
        for a, b in [*contrasts(), ("P4", "coarse_only_P6")]:
            diff = by_arm[a] - by_arm[b]
            lo, hi = m42_compare.bootstrap(diff)
            comparison = a+"_minus_"+b
            if b != "coarse_only_P6":
                row = expected[comparison, cohort]
                check(np.allclose([diff.mean(), lo, hi], [float(row[k]) for k in ("mean", "ci_low", "ci_high")],
                                  rtol=1e-10, atol=1e-12), "ROI point or interval mismatch")
            leaves = (diff.sum()-diff)/(len(diff)-1)
            checks.append(dict(cohort=cohort, comparison=comparison, exams=len(exams), delta=diff.mean(),
                               ci_low=lo, ci_high=hi, better=(diff < 0).sum(), worse=(diff > 0).sum(),
                               leave_one_out_positive=(leaves > 0).sum(), leave_one_out_negative=(leaves < 0).sum()))
    table(out/"roi_means.csv", means)
    table(out/"sensitivity.csv", checks)
