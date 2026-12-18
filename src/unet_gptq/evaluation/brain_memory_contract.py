"""CPU-only validation and pairing rules shared by the scheduler and report."""
from itertools import permutations
import math
from statistics import median

ORDERS = ("ABC","BCA","CAB","CBA","BAC","ACB")
METRICS = ("magnitude_nmse","complex_nmse","ssim","dc")
PHASES = ("T0","T1","warmup","T2","T3","T4","T5","T4","T5","T4","T5")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def schedule():
    cases = ["s1","s2","s3","s4"]
    require(set(ORDERS) == {"".join(p) for p in permutations("ABC")}, "unbalanced order")
    yield (0,"setup","ABC")
    for i,order in enumerate(ORDERS):
        for case in cases[i%4:] + cases[:i%4]:
            yield (i+1,case,order)


def validate_stages(stages, arm):
    require(tuple(r["phase"] for r in stages) == PHASES and
            [r["repeat"] for r in stages] == [0]*5 + [1,1,2,2,3,3], "stage order")
    for r in stages:
        p = r["phase"]
        require(r["end_reserved"] >= r["end_allocated"] >= 0, "allocator endpoints")
        if p in ("T0","T2","T5"):
            continue
        require(0 < r["seconds"] < float("inf") and r["before_reserved"] >= r["before_allocated"] >= 0
                and r["peak_reserved"] >= r["peak_allocated"], "time or reserved peak")
        for k in ("allocated","reserved"):
            require(r["peak_"+k] >= max(r["before_"+k],r["end_"+k])
                    and r["extra_"+k] == r["peak_"+k]-r["before_"+k], "bad peak")
        if p != "T1":
            require(r["layers"] == 55 and r["calls_per_layer"] == (1 if p=="T3" else 120)
                    and r["runtime_packs"] == 0, "layer calls")
    require(stages[0]["end_allocated"] == stages[1]["before_allocated"] == 0, "dirty T0")
    require(stages[1]["end_allocated"] > 0 and stages[2]["before_allocated"] > stages[1]["end_allocated"],
            "missing model or input")
    t5 = [s["end_allocated"] for s in stages if s["phase"]=="T5"]
    require(len(set(t5)) == 1, "unstable T5")
    require(all(s["before_allocated"] == t5[0] for s in stages if s["phase"]=="T4"), "retained output")


def validate_result(r, job, inputs, uuid):
    require(r["status"] == "success" and all(r[k] == v for k,v in job.items())
            and r["device_uuid"] == uuid and r["weight_kind"]=="model", "job/device mismatch")
    c = inputs["cases"][job["case"]]
    require(r["role"] == c["role"] == ("setup" if job["block"]==0 else "evaluation"), "setup leakage")
    expected = {k:inputs[k] for k in ("fp","w4","grid","alpha")}
    expected.update({k:c[k] for k in ("shape","mask","source","noise","observation")})
    require(r["provenance"] == expected, "wrong provenance")
    require(len(r["proofs"]) == 3 and all(p == r["proofs"][0] for p in r["proofs"]), "output drift")
    require(r["arm"]=="A" or r["historical_match"] is True, "historical output drift")
    require(all(math.isfinite(r["quality"][k]) for k in METRICS if r["quality"][k] is not None)
            and (all(r["quality"][k] is not None for k in METRICS) or r["issues"]), "invalid score")
    validate_stages(r["stages"],r["arm"])


def validate_triplet(rows):
    require(len(rows)==3 and {r["arm"] for r in rows}==set("ABC"), "missing/duplicate arm")
    for r in rows:
        require(r["status"]=="success" and all(r[k] == rows[0][k] for k in
                ("run_id","case","block","attempt","weight_kind","device_uuid","inputs","plan","provenance","role")),
                "unpaired run")
        require(r["quality"]["reference"] == rows[0]["quality"]["reference"] and
                all(r["proofs"][0][k]==rows[0]["proofs"][0][k] for k in ("zero_filled","sensitivity","scale")),
                "reference or calibration mismatch")


def intervals(rows):
    seen = set()
    last = 0
    for r in rows:
        require(r["id"] not in seen and last <= r["start"] < r["end"], "duplicate or overlapping process")
        seen.add(r["id"])
        last = r["end"]


def representative(r):
    stages = r["stages"]
    t4 = [s for s in stages if s["phase"]=="T4"]
    result = dict(storage=sum(v["unique"] for v in r["storage"]),
                  target=sum(v["unique"] for v in r["storage"] if v["role"] in ("weight","tiles","scale_zero")),
                  inputs=r["resident_inputs"], t1_s=stages[1]["seconds"], pack_s=r["pack_s"],
                  t3_s=stages[4]["seconds"], t4_s=median(s["seconds"] for s in t4))
    for k in ("allocated","reserved"):
        result["resident_"+k] = stages[1]["end_"+k]-stages[0]["end_"+k]
        result["t5_minus_t2_"+k] = stages[-1]["end_"+k]-stages[3]["end_"+k]
        result["t4_median_"+k] = median(s["peak_"+k] for s in t4)
        for m in ("peak_","extra_"):
            result["t3_"+m+k] = stages[4][m+k]
            result["t4_"+m+k] = max(s[m+k] for s in t4)
    result.update({k:r["quality"][k] for k in METRICS})
    return result


def paired(baseline, candidate):
    if baseline is None or candidate is None:
        return None,None,None
    return (candidate-baseline, candidate/baseline if baseline else None,
            100*(baseline-candidate)/baseline if baseline else None)
