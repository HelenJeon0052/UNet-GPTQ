"""M4-1.5: freeze sigma policies using train-only W4-ref FP32 measurements."""
import argparse
import hashlib
import inspect
import math
from pathlib import Path

import numpy as np
import yaml

from . import m4_plan, m4_sensitivity, m42
from .m4_plan import BUDGET, COARSE, SEEDS, TOTAL
from .paired import check, load, read_csv, sha, table, write_json

BINS = 10
EPS = 1e-12


def scores(errors, energy):
    """Normalize each observation before averaging, only for the auxiliary score."""
    check(errors.shape == (3, TOTAL, 2) and energy.shape == errors.shape[:2]
          and np.isfinite(errors).all() and (errors >= 0).all()
          and np.isfinite(energy).all() and (energy > 0).all(), "invalid M4-1 observations")
    gain = errors[:, :, 0] - errors[:, :, 1]
    raw, norm = gain.mean(axis=0), (gain / (energy + EPS)).mean(axis=0)
    check(np.isfinite(raw).all() and np.isfinite(norm).all(), "nonfinite sensitivity")
    return raw, norm


def inputs(args):
    """Require the frozen plan's input fingerprints, without reading validation scores."""
    root = args.trial
    files = dict(m0=args.manifest, protocol=args.protocol, previous=args.previous,
                 m41=args.profile/"policy.json", per_case=args.profile/"per_case.csv",
                 calibration=args.profile/"activation_calibration.json",
                 sensitivity=args.profile/"sensitivity.csv", fp=root/"run/selected_fp.pt",
                 w4=root/"w4-g64/model/weights_w4.pt", w4_manifest=root/"w4-g64/model/manifest.json",
                 policies=args.prepared/"m42-plan/policies.json", preview=m42.PREVIEW)
    frozen = load(args.prepared/"inputs.json")
    hashes = {key: sha(path) for key, path in files.items()}
    check(all(hashes[k] == frozen[k] for k in files), "input differs from verified M4-2")
    plan = load(files["policies"])
    arms = m42.verify_plan(plan).copy()
    arms["B1"] = plan["legacy_B1"]
    p, old, errors, energy, _ = m4_sensitivity.read_inputs(args.profile, args.previous)
    cal, w4 = load(files["calibration"]), load(files["w4_manifest"])
    check(p["trajectory"] == "W4-ref FP32 activations"
          and p["score"] == "mean_calib(sum((eps_A4-eps_ref)^2) - sum((eps_A8-eps_ref)^2))"
          and p["protocol"] == plan["protocol"] == yaml.safe_load(args.protocol.read_text())
          and p["protocol"]["selected_fp_sha256"] == hashes["fp"] == w4["fp_checkpoint_sha256"]
          and p["w4_manifest_sha256"] == hashes["w4_manifest"]
          and p["manifest_sha256"] == cal["manifest_sha256"] == hashes["m0"]
          and cal["w4_sha256"] == w4["w4_checkpoint_sha256"] == hashes["w4"]
          and plan["w4_sha256"] == hashes["w4"]
          and plan["manifest_sha256"] == hashes["m0"]
          and plan["activation_calibration_sha256"] == hashes["calibration"]
          and plan["trace_npz_sha256"] == frozen["trace"]
          and plan["selection_sha256"] == hashes["m41"]
          and plan["previous_policy_sha256"] == hashes["previous"], "inconsistent model or policy")
    check(p["integer_bounds"] == {"4": [-8, 7], "8": [-128, 127]}
          and cal["zero_point"] == p["zero_point"] == 0
          and cal["method"] == "static per-layer absmax" and cal["scales"] == p["scales"]
          and len(cal["scales"]) == cal["sites"] == 55
          and {k+".weight" for k in cal["scales"]} == set(w4["quantized_parameters"]),
          "different activation calibration")
    chosen = m4_plan.train_selection(p, load(args.manifest)["volumes"], hashes["w4"], hashes["calibration"])
    m4_plan.verify_ranking(files["sensitivity"], p, chosen)
    legacy = m4_plan.previous_selection(old, p)
    check([i for i, b in enumerate(arms["C12"]) if b == 8] == chosen
          and [i for i, b in enumerate(arms["B1"]) if b == 8] == legacy, "different M4-2 schedules")
    trace = [[c["stage"], c["t"]] for c in plan["calls"]]
    cases = w4["calibration"]["cases"]
    check(p["stage_t"] == trace and len(cases) == len(cal["cases"]) == 3
          and [c["source_sha256"] for c in cases] == p["train_source_sha256"]
          and all(c["calls"] == trace and all(c[k] == v for k, v in side.items())
                  for c, side in zip(cases, cal["cases"])), "different training trace")
    raw, norm = scores(errors, energy)
    rows = read_csv(files["per_case"])
    check(len(rows) == 3 * TOTAL and all(math.isclose(float(r["E4"]) - float(r["E8"]),
          float(r["E4_minus_E8"]), rel_tol=1e-12) for r in rows), "wrong per-case difference")
    means = [[float(r["mean_E4"]), float(r["mean_E8"])] for r in read_csv(files["sensitivity"])]
    check(np.allclose(errors.mean(axis=0), means, rtol=1e-12, atol=0)
          and np.allclose(raw, p["sensitivity"], rtol=1e-12, atol=0), "different call averages")
    hashes["trace_npz"] = frozen["trace"]
    return hashes, arms, raw, norm


def coordinates(alpha, times):
    a = np.asarray(alpha, dtype=np.float64)
    check(a.shape == (1000,) and (a > 0).all() and (a < 1).all()
          and (np.diff(a) < 0).all(), "invalid cosine schedule")
    check(all(type(t) is int and 0 <= t < len(a) for t in times), "invalid timestep")
    a = a[times]
    return a, np.sqrt(1 - a), np.log(a) - np.log1p(-a)


def binning(log_snr, method):
    check(np.isfinite(log_snr).all() and method in ("quantile", "equal_width"), "bad bin inputs")
    edges = (np.quantile(log_snr, np.linspace(0, 1, BINS + 1), method="linear")
             if method == "quantile" else np.linspace(min(log_snr), max(log_snr), BINS + 1))
    return edges.tolist(), np.searchsorted(edges[1:-1], log_snr, side="right")


def subsets(sizes, gains):
    """Enumerate only nonempty bins. The empty policy remains feasible."""
    check(len(sizes) == len(gains) <= BINS and np.isfinite(gains).all()
          and all(isinstance(n, (int, np.integer)) and n >= 0 for n in sizes), "bad bin table")
    choices = {(): (0, 0.)}
    for i, (size, gain) in enumerate(zip(sizes, gains)):
        if size:
            choices.update({ids + (i,): (cost + int(size), value + float(gain))
                            for ids, (cost, value) in choices.items()})
    return choices


def select(choices, budget):
    check(type(budget) is int and budget >= 0, "invalid call budget")
    return min((ids for ids, (cost, _) in choices.items() if cost <= budget),
               key=lambda ids: (-choices[ids][1], choices[ids][0], ids))


def controls(choices, best):
    """Sample distinct alternatives in the predeclared seed order."""
    pool = sorted(ids for ids, (cost, _) in choices.items()
                  if ids != best and cost == choices[best][0])
    for seed in SEEDS:
        if not pool:
            break
        rng = np.random.Generator(np.random.PCG64(seed))
        yield seed, pool.pop(int(rng.integers(len(pool))))


def diagnostics(log_snr, raw, norm):
    for method in ("quantile", "equal_width"):
        _, ids = binning(log_snr, method)
        sizes = np.bincount(ids, minlength=BINS)
        for metric, s in (("squared_l2", raw), ("normalized", norm)):
            choices = subsets(sizes, np.bincount(ids, weights=s, minlength=BINS))
            for k in (10, BUDGET, 20, 40):
                best = select(choices, k)
                n, gain = choices[best]
                yield dict(binning=method, metric=metric, target=k, realized=n,
                           exact_options=sum(c == k for c, _ in choices.values()),
                           alternatives=sum(c == n for c, _ in choices.values()) - 1,
                           selected_bins=" ".join(map(str, best)), proxy_gain=gain,
                           refine_a8=int(np.isin(ids[COARSE:], best).sum()))


def generate(ids, choices, chosen):
    """P4 has priority when multiple policy labels represent one schedule."""
    def by_bin(name, bins, seed=None):
        bits = np.where(np.isin(ids, bins), 8, 4).tolist()
        return name, bits, bins, BUDGET, seed

    check(np.all(np.bincount(ids, minlength=BINS) == BUDGET), "unexpected primary bin sizes")
    best = select(choices, BUDGET)
    yield by_bin("P4", best)
    yield "P0", [4] * TOTAL, None, 0, None
    for name, i in (("P1", 0), ("P2", (BINS - 1) // 2), ("P3", BINS - 1)):
        yield by_bin(name, (i,))
    yield "P5", [4] * COARSE + [8] * (TOTAL - COARSE), None, TOTAL - COARSE, None
    for seed, bins in controls(choices, best):
        yield by_bin(f"P6_{seed}", bins, seed)
    if choices[best][0] == BUDGET:
        random_calls = m4_plan.schedules(chosen)
        for seed in SEEDS:
            yield f"P6_call_{seed}", random_calls[f"B2_{seed}"], None, BUDGET, seed
    yield "P7", [8] * TOTAL, None, TOTAL, None


def freeze(out, hashes, arms, raw, norm, alpha):
    trace = m4_plan.calls()
    a, sigma, log_snr = coordinates(alpha, [r["t"] for r in trace])
    edges, ids = binning(log_snr, "quantile")
    calls = [dict(**c, stage_call_index=i if i < COARSE else i - COARSE, alpha_bar=float(a[i]),
                  sigma=float(sigma[i]), log_snr=float(log_snr[i]), bin_id=int(ids[i]))
             for i, c in enumerate(trace)]
    sizes = np.bincount(ids, minlength=BINS)
    gains = np.bincount(ids, weights=raw, minlength=BINS)
    choices = subsets(sizes, gains)
    best = select(choices, BUDGET)
    realized = choices[best][0]
    top = np.argsort(-raw, kind="stable")[:BUDGET].tolist()
    check(sorted(top) == [i for i, b in enumerate(arms["C12"]) if b == 8], "C12 differs")
    policies = list(generate(ids, choices, top))
    folder = out/"candidate_policies"
    out.mkdir(parents=True, exist_ok=False)
    folder.mkdir()
    table(out/"calls.csv", [dict(**c, S_j=raw[i], normalized_S_j=norm[i]) for i, c in enumerate(calls)])
    table(out/"bins.csv", [
        dict(bin_id=i, left=edges[i], right=edges[i+1], calls=sizes[i],
             coarse=int((ids[:COARSE] == i).sum()), refine=int((ids[COARSE:] == i).sum()),
             sum_S=gains[i], mean_S=gains[i]/sizes[i], normalized_sum=norm[ids == i].sum(),
             P4=i in best) for i in range(BINS)])
    table(out/"budget_diagnostics.csv", list(diagnostics(log_snr, raw, norm)))
    table(out/"matched_subsets.csv", [
        dict(bins=" ".join(map(str, bins)), calls=n, sum_S=g, P4=bins == best,
             policy_ids=" ".join(name for name, _, b, _, _ in policies if b == bins))
        for bins, (n, g) in sorted(choices.items()) if n == realized])
    common = dict(schema_version=1, experiment="M4-1.5", status="frozen", weight_bits=4,
                  reference="W4-ref FP32", score="mean_train(E4-E8), squared L2",
                  scheduler_id="cosine_alpha_bar(1000)", expected_calls=TOTAL, budget_unit="calls",
                  binning=dict(coordinate="log_snr", method="quantile", bins=BINS, edges=edges,
                               boundary="right", quantile_method="linear"), provenance=hashes)
    canonical = {tuple(bits): name for name, bits in arms.items()}
    table(out/"existing_comparisons.csv", [
        dict(policy_id=name, sum_S=raw[np.array(bits) == 8].sum(),
             coarse_a8=bits[:COARSE].count(8), refine_a8=bits[COARSE:].count(8),
             overlap_P4=int(((np.array(bits) == 8) & np.isin(ids, best)).sum()))
        for name, bits in arms.items()])
    summary, mapping = [], {}
    for name, bits, bins, target, seed in policies:
        check(len(bits) == TOTAL and set(bits) <= {4, 8} and bits.count(8) <= target,
              "bad candidate bits")
        selected = np.array(bits) == 8
        if bins is not None:
            check(np.array_equal(selected, np.isin(ids, bins)) and choices[bins][0] == bits.count(8),
                  "inconsistent bin schedule")
        mapping[name] = canonical.setdefault(tuple(bits), name)
        meta = dict(policy_id=name, canonical_id=mapping[name], target_budget=target,
                    realized_budget=bits.count(8), average_activation_bits=sum(bits)/TOTAL)
        spec = dict(**common, **meta, activation_bits_by_call=bits,
                    call_policy=[dict(**c, activation_bits=b) for c, b in zip(calls, bits)])
        if bins is not None:
            spec["selected_bin_ids"] = list(bins)
        if seed is not None:
            spec["random_seed"] = seed
        write_json(folder/f"{name}.json", spec)
        overlap = {f"overlap_{k}": int((selected & (np.array(v) == 8)).sum()) for k, v in arms.items()}
        summary.append(dict(**meta, coarse_a8=bits[:COARSE].count(8), refine_a8=bits[COARSE:].count(8),
                            selected_bins=" ".join(map(str, bins or ())), sum_S=raw[selected].sum(),
                            normalized_sum=norm[selected].sum(), **overlap,
                            call1=" ".join(map(str, np.flatnonzero(selected)+1))))
    table(out/"candidate_summary.csv", summary)
    checksums = {str(f.relative_to(out)): sha(f) for f in sorted(out.rglob("*")) if f.is_file()}
    write_json(out/"manifest.json", dict(**common, files=checksums, canonical_ids=mapping,
               primary="P4", matched_controls=[f"P6_{s}" for s, _ in controls(choices, best)],
               control_rule="PCG64(seed) index without replacement from sorted alternatives",
               seeds=list(SEEDS), tie_break="max gain, min cost, lexicographic bin IDs",
               normalized_epsilon=EPS, numpy=np.__version__, train_exams=3, measurements=360,
               top12_normalized_overlap=len(set(top) & set(np.argsort(-norm, kind="stable")[:BUDGET]))))
    print(f"Frozen {len(summary)} labels, {len(set(mapping.values()))} distinct schedules. "
          f"P4 bins {best}, A8 {realized}/{TOTAL}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "previous", "prepared", "trial", "manifest", "protocol", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    hashes, arms, raw, norm = inputs(args)
    from brain_ddpm_scratch_v1.train import cosine_alpha_bar
    alpha = cosine_alpha_bar(1000, "cpu").numpy()
    hashes.update(generator=sha(Path(__file__)), scheduler=sha(Path(inspect.getfile(cosine_alpha_bar))),
                  alpha_bar=hashlib.sha256(alpha.tobytes()).hexdigest())
    freeze(args.out, hashes, arms, raw, norm, alpha)


if __name__ == "__main__":
    main()
