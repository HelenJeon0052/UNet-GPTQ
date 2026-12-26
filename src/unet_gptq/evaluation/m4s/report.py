"""Recheck fixed-C12 selection from private raw tables and print an aggregate report."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from ..m4_audit import read, require, scores


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(x, y):
    require(math.isclose(float(x), float(y), rel_tol=1e-12, abs_tol=1e-10), "summary mismatch")


def diagnostics(root, names):
    exact = root / "exact"
    proof = load(exact / "verified.json")
    for key in ("summary", "layers"):
        require(digest(exact / f"diagnostics_exact_{key}.csv") == proof[key], "changed diagnostic")
    expected = {(n, stage, b) for n in names for stage in ("coarse", "refine") for b in (4, 8)}
    for path in (root / "fit/diagnostics_summary.csv", exact / "diagnostics_exact_summary.csv"):
        rows = read(path)
        data = {(r["method"], r["stage"], int(r["bits"])): r for r in rows}
        require(len(rows) == len(expected) and data.keys() == expected, "wrong diagnostic coverage")
        for (name, stage, bits), row in data.items():
            ref = data["layer_absmax", stage, 4]
            for key in ("elements", "signal_sum", "input_zero"):
                close(row[key], ref[key])
            close(row["mse"], float(row["error_sum"]) / int(row["elements"]))
            close(row["sqnr_db"], 10 * math.log10(float(row["signal_sum"]) / float(row["error_sum"])))
            close(row["newly_zero"], float(row["zero_code"]) - float(row["input_zero"]))
            require(all(0 <= float(row[k]) <= 1 for k in ("zero_code", "saturation", "newly_zero")),
                    "invalid frequency")
    return data


def verify(root):
    selected = load(root / "selected_scale.json")
    design = load(root / "design.json")
    names = {s+"_"+m for s in design["scope"] for m in design["method"]}
    rows = read(root / "selection.csv")
    ranking = {r["method"]: r for r in rows}
    meta = selected["provenance"]
    require(len(rows) == len(names) == 9 and ranking.keys() == names, "missing method")
    require(digest(root / "selection.csv") == selected["selection_sha256"]
            and digest(root / "design.json") == meta["design"]
            and digest(root / "fit/scales.json") == meta["fit"]
            and load(root / "exact/verified.json")["provenance"] == meta, "changed inputs")
    bank = load(root / "fit/scales.json")
    winner = selected["method"]
    require(selected["scales"] == bank["tables"][winner]
            and selected["groups"] == bank["groups"][winner.split("_")[0]], "changed selected table")
    baseline = root / "baseline"
    require(digest(baseline / "per_case.csv") == load(root / "baseline_verified.json")["per_case"],
            "changed baseline")
    base = read(baseline / "per_case.csv")
    policy = load(baseline / "policy.json")
    bits = selected["activation_bits_by_call"]
    require(len(bits) == 120 and bits.count(8) == 12 and bits.count(4) == 108
            and [j for j, b in enumerate(bits) if b == 8] == policy["b1_calls_zero_based"], "changed C12")
    stability = read(root / "exam_stability.csv")
    by_exam = {(r["method"], int(r["calibration_position"])): r for r in stability}
    require(len(by_exam) == len(stability) == 27, "wrong stability coverage")
    means, by_phase = {}, {}
    fields = ("train_index", "slice_index", "call_index", "t", "stage", "pixels", "ref_energy")
    for name, row in ranking.items():
        directory = root / "profile-fixed" / name
        info = load(directory / "profile.json")
        raw = directory / "per_case.csv"
        require(info["method"] == name and info["provenance"] == meta
                and info["per_case_sha256"] == digest(raw)
                and info["sensitivity_sha256"] == digest(directory / "sensitivity.csv"), "changed profile")
        tables = bank["tables"][name]
        require(set(tables) == set(bank["groups"][name.split("_")[0]])
                and all(sites.keys() == policy["scales"].keys() for sites in tables.values())
                and all(set(pair) == {"4", "8"} and all(math.isfinite(v) and v > 0 for v in pair.values())
                        for sites in tables.values() for pair in sites.values())
                and int(row["scale_count"]) == info["scale_count"] == len(tables)*110, "invalid scale table")
        result = scores(argparse.Namespace(per_case=raw, delta=0., candidates=None))
        require(result["metrics"]["squared_l2"]["top12"] == info["diagnostic_top12_call0"], "rank drift")
        records = read(raw)
        for k, (r, b) in enumerate(zip(records, base, strict=True)):
            require(int(r["call_index"]) == k % 120 and all(r[f] == b[f] for f in fields),
                    "reference or order mismatch")
            if name == "layer_absmax":
                require(all(float(r[f]) == float(b[f]) for f in ("E4", "E8")), "changed baseline errors")
        for path, schedule in (("C12", bits), ("A4", [4]*120), ("A8", [8]*120)):
            values = [float(r[f"E{schedule[k % 120]}"]) for k, r in enumerate(records)]
            for phase, span in (("all", range(120)), ("coarse", range(100)), ("refine", range(100, 120))):
                exams = [fmean(values[i*120+j] for j in span) for i in range(3)]
                close(row[f"{phase}_{path}"], fmean(exams))
                by_phase[name, phase, path] = exams
                if phase == "all" and path == "C12":
                    means[name] = exams

    def ordered(drop=None):
        return sorted(names, key=lambda n: (fmean(x for i, x in enumerate(means[n]) if i != drop),
                                            int(ranking[n]["scale_count"]), n))
    require(ordered() == list(ranking), "wrong rank order")
    best = ordered()[0]
    baseline_mean = fmean(means["layer_absmax"])
    require(winner == (best if fmean(means[best]) < baseline_mean else "layer_absmax"), "wrong winner")
    for rank, (name, row) in enumerate(ranking.items(), 1):
        signs, wins = [], 0
        for i, (x, b) in enumerate(zip(means[name], means["layer_absmax"])):
            record = by_exam[name, i]
            close(x, record["c12_sse"])
            signs.append((x > b) - (x < b))
            fold = ordered(i).index(name)+1
            require(int(record["sign_vs_baseline"]) == signs[-1]
                    and int(record["rank_without_this_exam"]) == fold, "exam mismatch")
            wins += fold == 1
        close(row["delta_vs_absmax"], fmean(means[name]) - baseline_mean)
        require(int(row["rank"]) == rank and int(row["loo_wins"]) == wins
                and all(int(row[key+"_exams"]) == signs.count(j)
                        for j, key in enumerate(("improved", "unchanged", "worse"), -1)), "stability mismatch")
    return winner, ranking, diagnostics(root, names), by_phase


def report(root):
    winner, ranking, data, by_phase = verify(root)
    ref = float(ranking["layer_absmax"]["all_C12"])
    delta = 100*(float(ranking[winner]["all_C12"])/ref-1)
    print("# M4-S-1~4 활성값 스케일 비교\n")
    print(f"**선정 조건은 `{winner}`이며 기준 대비 고정 C12의 평균 출력 SSE 변화율은 {delta:+.2f}%다.**\n")
    print("일반 100k GPTQ W4, FP32 기준 궤적, train 3검사 × 120회 × 9조건을 사용했다. "
          "기존 C12의 A8 12회를 고정했다. 매 검사에서 호출별 ε 출력의 제곱오차합을 평균하고 검사별 동일 가중치를 적용했다.\n")
    print("| 순위 | 조건 | scale 수 | C12 | Coarse | Refine | 전체 A4 | 전체 A8 | 개선 검사 | 한 검사 제외 1위 |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, row in ranking.items():
        vals = " | ".join(f"{float(row[f]):,.2f}" for f in ("all_C12", "coarse_C12", "refine_C12", "all_A4", "all_A8"))
        print(f"| {row['rank']} | {name} | {row['scale_count']} | {vals} | {row['improved_exams']}/3 | {row['loo_wins']}/3 |")
    print("\n## 선정 조건과 층별 AbsMax의 검사별 비교\n")
    print("C12는 Coarse 100회와 Refine 20회에 호출 수만큼 가중치를 준다. 단계별 차이는 각 단계 내에서 계산했다.\n")
    print("| 실행 | 단계 | 기준 SSE | 선정 SSE | 변화율 | 개선 | 동률 | 악화 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for path in ("C12", "A4", "A8"):
        for phase in ("all", "coarse", "refine"):
            old = by_phase["layer_absmax", phase, path]
            new = by_phase[winner, phase, path]
            signs = [(x > b) - (x < b) for x, b in zip(new, old)]
            change = 100 * (fmean(new)/fmean(old) - 1)
            print(f"| {path} | {phase} | {fmean(old):,.2f} | {fmean(new):,.2f} | {change:+.2f}% | "
                  f"{signs.count(-1)} | {signs.count(0)} | {signs.count(1)} |")
    print("\n## 고정 C12와 민감도 상위 12회의 위치\n")
    fixed = load(root / "selected_scale.json")["activation_bits_by_call"]
    folder = root / "profile-fixed" / winner
    top = load(folder / "profile.json")["diagnostic_top12_call0"]
    trace = read(folder / "sensitivity.csv")
    require([int(r["call_index"]) for r in trace] == list(range(120))
            and [int(r["call_index"]) for r in trace if int(r["rank"]) <= 12] == top, "invalid trace")
    overlap = sum(fixed[j] == 8 for j in top)
    print(f"기존 C12는 Coarse에만 A8 12회를 배정한다. 선정 스케일에서 E4 − E8의 검사 평균이 높은 "
          f"12회 중 기존 A8과 겹치는 호출은 {overlap}개다. 이 순위는 진단용이며 이번 비교의 C12는 유지했다.\n")
    print("| 단계 | 상위 호출 수 | 호출 번호 (0 기반) | t |")
    print("|---|---:|---|---|")
    for stage in ("coarse", "refine"):
        calls = [j for j in top if trace[j]["stage"] == stage]
        print(f"| {stage} | {len(calls)} | {', '.join(map(str, calls))} | "
              f"{', '.join(trace[j]['t'] for j in calls)} |")
    print("\n## 기준 층 입력 전체의 진단\n")
    print("| 조건 | 단계 | 비트 | SQNR (dB) | 포화 (%) | 0 코드 (%) | 새로 0 (%) |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for (name, stage, bits), row in data.items():
        if name in {"layer_absmax", winner}:
            pct = " | ".join(f"{100*float(row[k]):.5f}" for k in ("saturation", "zero_code", "newly_zero"))
            print(f"| {name} | {stage} | {bits} | {float(row['sqnr_db']):.3f} | {pct} |")
    print("\nAbsMax는 전체 최댓값을, percentile과 MSE는 가중 표본을 사용했다. "
          "진단은 W4 기준 층 입력 전체로 계산했다. 한 검사 제외 순위는 적합한 스케일을 유지한 안정성 진단이다. "
          "선택과 적합에 같은 세 검사를 사용했다. 순환 복원의 영상·ROI 품질과 실제 정수 커널 성능은 별도 검증이 필요하다.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
