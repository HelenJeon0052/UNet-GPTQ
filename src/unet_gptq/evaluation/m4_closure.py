"""Score the original AbsMax trajectories without using validation outcomes."""
from itertools import combinations
from pathlib import Path

import numpy as np

from .m4_plan import calls
from .m4_sensitivity import compare, ordinal
from .paired import check, read_csv, sha, table, write_json


def scores(data):
    check(data.shape == (3, 120, 3) and np.isfinite(data).all()
          and (data >= 0).all() and (data[:, :, 2] > 0).all(), "invalid profile")
    e4, e8, d = data.transpose(2, 0, 1)
    return dict(sse=e4-e8, relative=(np.sqrt(e4)-np.sqrt(e8))/np.sqrt(d), normalized=(e4-e8)/d)


def top(x):
    return np.flatnonzero(ordinal(x) <= 12).tolist()


def stability(values):
    mean = values.mean(0)
    ordered = np.sort(mean)[::-1]
    sets = [set(top(v)) for v in values]
    folds = []
    for i, v in enumerate(values):
        chosen = top(np.delete(values, i, axis=0).mean(0))
        folds.append(dict(excluded=i, call0=chosen, overlap=len(set(chosen) & set(top(mean))),
                          held_gain=float(v[chosen].sum())))
    margin = float(ordered[11]-ordered[12])
    return dict(top12=top(mean), margin=margin, margin_pct=100*margin/abs(ordered[11]) if ordered[11] else None,
                common=len(set.intersection(*sets)), union=len(set.union(*sets)),
                case_vs_mean=[compare(v, mean, 12) for v in values],
                pairwise=[compare(a,b,12) for a,b in combinations(values,2)], loo=folds,
                late_negative_counts=(values[:,112:] < 0).sum(axis=0).tolist(),
                late_means=mean[112:].tolist())


def analyze(dest, profile, feedback, fp32, legacy, policy):
    old = read_csv(profile/"per_case.csv")
    check(len(old) == 360 and all(int(r["train_index"]) == policy["calibration_records"][i//120]
          and int(r["call_index"]) == i%120 and [r["stage"], int(r["t"])] == policy["stage_t"][i%120]
          for i,r in enumerate(old)), "unexpected W4 reference order")
    reference = np.array([[float(r[k]) for k in ("E4", "E8", "ref_energy")] for r in old]).reshape(3,120,3)
    check(np.array_equal(reference[:,0,:], feedback[:,0,:]), "initial probes differ")
    check(np.allclose(scores(reference)["sse"].mean(0), policy["sensitivity"], rtol=1e-6, atol=1e-8)
          and top(scores(reference)["sse"].mean(0)) == policy["b1_calls_zero_based"], "SSE mismatch")
    previous = np.asarray(legacy["calibration_mean_relative_l2"])
    replay = fp32.mean(0, dtype=np.float32)
    gains = replay[:,0].astype(float)-replay[:,1]
    check(np.allclose(gains, previous[:,0]-previous[:,1], rtol=1e-5, atol=1e-6)
          and top(gains) == legacy["b1_calls_zero_based"], "FP32 rank mismatch")
    detailed, ranking, arrays, cells = [], [], {}, {}
    for trajectory, raw in (("W4-ref", reference), ("A4-feedback", feedback)):
        metrics = scores(raw)
        for i in range(3):
            for j,c in enumerate(calls()):
                a,b,d = raw[i,j]
                detailed.append(dict(trajectory=trajectory, position=i, **c, E4=a, E8=b, ref_energy=d,
                    fp32_A4=float(fp32[i,j,0]) if trajectory == "A4-feedback" else None,
                    fp32_A8=float(fp32[i,j,1]) if trajectory == "A4-feedback" else None,
                    **{k:v[i,j] for k,v in metrics.items()}))
        for metric, values in metrics.items():
            key = trajectory+"_"+metric
            arrays[key] = values
            cells[key] = stability(values)
            mean = values.mean(0)
            ranks = ordinal(mean)
            for j,c in enumerate(calls()):
                ranking.append(dict(trajectory=trajectory, metric=metric, **c, score=mean[j], rank=ranks[j],
                                    a8=ranks[j]<=12))
    pairs = {a+" vs "+b: dict(pooled=compare(x.mean(0), y.mean(0), 12),
                             by_case=[compare(u,v,12) for u,v in zip(x,y)])
             for (a,x),(b,y) in combinations(arrays.items(),2)}
    table(dest/"profile_2x2.csv", detailed)
    table(dest/"rankings.csv", ranking)
    write_json(dest/"profile_summary.json", dict(replay_gate=True, reference_reused=True,
               normalized_delta=0, cells=cells, comparisons=pairs, analysis=sha(Path(__file__)),
               legacy_max_abs_gain_error=float(np.max(np.abs(gains-(previous[:,0]-previous[:,1]))))))
