"""Train-only M4-S. Reproduce M4-1, fit nine tables, measure inputs and compare fixed C12."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from .. import m4_profile as profile, m4_sigma
from ..paired import check, load, read_csv, sha, table, write_json
from .scales import (BITS, CAP, EDGES, METHODS, NAMES, QUANTILE, SCOPES, CalibrationHooks,
                     fit, partitions, save_diagnostics)


def baseline(args):
    root = args.out/"baseline"
    if not root.exists():
        check(not args.check_only, "missing baseline")
        profile.run(argparse.Namespace(**(vars(args) | {"out": root})))
    frozen = load(args.profile/"activation_calibration.json")
    check(load(root/"activation_calibration.json") == frozen, "baseline scales or samples changed")
    original = load(args.profile/"policy.json")
    current = load(root/"policy.json")
    for field in ("backend", "stage_t", "manifest_sha256", "protocol", "w4_sha256", "integer_bounds",
                  "train_source_sha256", "trajectory", "scales", "b1_calls_zero_based"):
        check(current[field] == original[field], "baseline drift: "+field)
    old, new = [read_csv(p/"per_case.csv") for p in (args.profile, root)]
    check(len(old) == len(new) == 360 and old == new, "baseline per-case profile changed")
    check(read_csv(root/"sensitivity.csv") == read_csv(args.profile/"sensitivity.csv"), "rank drift")
    print("S1 passed: 110 scales and 360 E4/E8/energy records match.", flush=True)
    return frozen, new, np.array([float(r["ref_energy"]) for r in new]).reshape(3, 120)


def save_profile(root, method, data, records, trace, bank, groups, provenance):
    dest = root/"profile-fixed"/method
    dest.mkdir(parents=True)
    details = []
    for old, (e4, e8, energy) in zip(records, data.reshape(-1, 3).tolist(), strict=True):
        check(energy == float(old["ref_energy"]), "different reference input trajectory")
        details.append(dict(old, E4=e4, E8=e8, E4_minus_E8=e4-e8, ref_energy=energy,
                            mse_gain=(e4-e8)/int(old["pixels"])))
    table(dest/"per_case.csv", details)
    ranked, top = profile.rank_calls(data[:, :, :2], trace)
    table(dest/"sensitivity.csv", ranked)
    write_json(dest/"profile.json", dict(method=method, diagnostic_top12_call0=top,
               reference="W4-ref FP32", scale_groups=groups[method.split("_")[0]],
               scale_count=sum(len(sites)*2 for sites in bank[method].values()),
               per_case_sha256=sha(dest/"per_case.csv"), sensitivity_sha256=sha(dest/"sensitivity.csv"),
               provenance=provenance))


def compare(arrays, counts, c12):
    """Minimize output SSE under the unchanged C12 schedule."""
    check(set(arrays) == set(counts) == set(NAMES), "incomplete scale experiment")
    check(len(c12) == 120 and c12.count(8) == 12 and set(c12) == {4, 8}
          and c12[100:] == [4]*20, "wrong C12 schedule")
    summaries, exam_scores = {}, {}
    for method, e in arrays.items():
        check(e.shape == (3, 120, 2) and (e >= 0).all() and np.isfinite(e).all(), "invalid E4/E8")
        mixed = np.where(np.array(c12) == 8, e[:, :, 1], e[:, :, 0])
        exam_scores[method] = mixed.mean(1)
        row = dict(method=method, scale_count=counts[method])
        for phase, idx in (("all", slice(None)), ("coarse", slice(100)), ("refine", slice(100, None))):
            for label, x in (("C12", mixed), ("A4", e[:, :, 0]), ("A8", e[:, :, 1])):
                row[f"{phase}_{label}"] = float(x[:, idx].mean(1).mean())
        summaries[method] = row
    def order(excluded=None):
        def key(name):
            vals = exam_scores[name]
            if excluded is not None:
                vals = np.delete(vals, excluded)
            return float(vals.mean()), counts[name], name
        return sorted(NAMES, key=key)
    ranks = order()
    base = "layer_absmax"
    folds = [order(i) for i in range(3)]
    for k, row in summaries.items():
        delta = exam_scores[k]-exam_scores[base]
        row.update(rank=ranks.index(k)+1, delta_vs_absmax=float(delta.mean()),
                   improved_exams=int((delta < 0).sum()), unchanged_exams=int((delta == 0).sum()),
                   worse_exams=int((delta > 0).sum()), loo_wins=sum(f[0] == k for f in folds))
    best = ranks[0]
    if summaries[best]["all_C12"] >= summaries[base]["all_C12"]:
        best = base
    by_exam = [dict(method=name, calibration_position=i, c12_sse=float(values[i]),
                    sign_vs_baseline=int(np.sign(values[i]-exam_scores[base][i])),
                    rank_without_this_exam=folds[i].index(name)+1)
               for name, values in exam_scores.items() for i in range(3)]
    return best, [summaries[name] for name in ranks], by_exam


def select(root, c12, provenance):
    scores, counts = {}, {}
    for name in NAMES:
        path = root/"profile-fixed"/name
        meta = load(path/"profile.json")
        check(meta["provenance"] == provenance and sha(path/"per_case.csv") == meta["per_case_sha256"],
              "unverified profile")
        counts[name] = meta["scale_count"]
        scores[name] = np.array([[float(r["E4"]), float(r["E8"])] for r in read_csv(path/"per_case.csv")])
        scores[name] = scores[name].reshape(3, 120, 2)
    best, ranking, exams = compare(scores, counts, c12)
    table(root/"selection.csv", ranking)
    table(root/"exam_stability.csv", exams)
    params = load(root/"fit/scales.json")
    write_json(root/"selected_scale.json", dict(method=best, selected_by="train fixed C12 mean SSE",
               previous="layer_absmax", reference="W4-ref FP32", calibration_exams=3,
               bits=BITS, zero_point=0, groups=params["groups"][best.split("_")[0]],
               scales=params["tables"][best], provenance=provenance, activation_bits_by_call=c12,
               selection_sha256=sha(root/"selection.csv")))
    print("S4 passed: selected", best, flush=True)


@torch.inference_mode()
def run(args):
    root = args.out
    design = load(root/"design.json")
    check(design["scope"] == list(SCOPES) and design["method"] == list(METHODS)
          and design["logsnr_edges"] == list(EDGES) and design["sample_per_layer_call"] == CAP
          and design["sample_seed"] == 1 and design["absolute_percentile"] == QUANTILE*100,
          "unexpected design")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    hashes, arms, _, _ = m4_sigma.inputs(args)
    hashes.update(design=sha(root/"design.json"), scales_code=sha(Path(__file__).with_name("scales.py")),
                  runner=sha(Path(__file__)), profiler=sha(Path(profile.__file__)))
    cal, records, energy = baseline(args)
    if args.check_only:
        return
    check(not (root/"selected_scale.json").exists(), "experiment already completed")
    if not (root/"baseline_verified.json").exists():
        write_json(root/"baseline_verified.json", dict(scale_matches=110, measurements=360,
                   exact_match=True, per_case=sha(root/"baseline/per_case.csv"), provenance=hashes))
    protocol = yaml.safe_load(args.protocol.read_text())
    cfg = yaml.safe_load((args.trial/"local.yaml").read_text())
    artifact = args.trial/"w4-g64/model"
    w4 = load(artifact/"manifest.json")
    sources = profile.calibration_inputs(args, protocol, cfg, w4)
    net, alpha, step, kind = profile.m2.load_fp(args.trial/"run/selected_fp.pt", args.manifest, 24, args.device)
    check((step, kind) == (100000, "model"), "not the frozen regular FP")
    net.load_state_dict(torch.load(artifact/"weights_w4.pt", map_location="cpu", weights_only=True))
    net.eval()
    trace = w4["calibration"]["cases"][0]["calls"]
    _, _, snr = m4_sigma.coordinates(alpha.cpu().numpy(), [t for _, t in trace])
    groups = partitions(trace, snr)
    hashes["scheduler"] = hashlib.sha256(alpha.cpu().numpy().tobytes()).hexdigest()
    def measure(bank=None, method=None):
        with CalibrationHooks(net, trace, groups, scales=bank, method=method) as h:
            check(set(h.layers) == cal["scales"].keys(), "unexpected layer list")
            data = profile.calibration_pass(h.probe if method else h.reference, h, sources, w4["calibration"],
                                            alpha, profile=bool(method))
            check(h.calls == 360, "missing calls")
            observed = data[:, :, 2] if method else torch.stack(h.energies).reshape(3, 120).cpu()
            check(np.array_equal(observed.numpy(), energy), "reference output energy mismatch")
        return h, data

    fit_dir = root/"fit"
    if not args.resume or not (fit_dir/"scales.json").is_file():
        hooks, _ = measure()
        fit_dir.mkdir()
        tables = fit(hooks.samples, groups, cal["scales"], fit_dir)
        del hooks
        write_json(fit_dir/"scales.json", dict(groups=groups, tables=tables, provenance=hashes))
    else:
        params = load(fit_dir/"scales.json")
        check(params["provenance"] == hashes and params["groups"] == groups, "changed fit inputs")
        tables = {name: {g: {l: {int(b): s for b, s in values.items()} for l, values in sites.items()}
                         for g, sites in by_group.items()} for name, by_group in params["tables"].items()}
    hashes["fit"] = sha(fit_dir/"scales.json")
    print("S2 passed: nine fitted conditions", flush=True)
    exact = root/"exact"
    if not args.resume or not (exact/"verified.json").exists():
        hooks, _ = measure(tables)
        exact.mkdir()
        totals = {key: [n, *t.tolist()] for key, (n, t) in hooks.totals.items()}
        save_diagnostics(exact, totals, True)
        write_json(exact/"verified.json", dict(provenance=hashes, summary=sha(exact/"diagnostics_exact_summary.csv"),
                   layers=sha(exact/"diagnostics_exact_layers.csv")))
    valid = load(exact/"verified.json")
    check(valid["provenance"] == hashes and valid["summary"] == sha(exact/"diagnostics_exact_summary.csv")
          and valid["layers"] == sha(exact/"diagnostics_exact_layers.csv"), "changed diagnostic")
    print("S3 passed: all-element reference-input diagnostics", flush=True)
    for method in NAMES:
        if args.resume and (root/"profile-fixed"/method/"profile.json").is_file():
            continue
        if method == "layer_absmax":
            data = torch.tensor([[float(row[k]) for k in ("E4", "E8", "ref_energy")]
                                 for row in records], dtype=torch.float64).reshape(3, 120, 3)
        else:
            _, data = measure(tables, method)
        save_profile(root, method, data, records, trace, tables, groups, hashes)
        print("Verified profile", method, flush=True)
    select(root, arms["C12"], hashes)


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("profile", "previous", "prepared", "trial", "manifest", "protocol", "data-root", "out"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.set_defaults(device="cuda")
    run(parser.parse_args())
