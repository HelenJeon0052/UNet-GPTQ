"""M4-2 extension. Verify the train-only sigma freeze before any validation work."""
import argparse
import hashlib
import inspect
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from brain_ddpm_scratch_v1.train import cosine_alpha_bar

from . import m4_sigma, m42, m42_report, m42_runner, paired
from .paired import check, load, sha, write_json

CONTROLS = tuple(f"P6_{seed}" for seed in m42.SEEDS)
SIGMA = ("P4", *CONTROLS)


def schedules(folder, hashes, arms, raw, norm, alpha):
    """Recompute selected bins and controls. A matching call count alone is insufficient."""
    manifest = load(folder/"manifest.json")
    with TemporaryDirectory() as tmp:
        rebuilt = Path(tmp)/"freeze"
        m4_sigma.freeze(rebuilt, hashes, arms, raw, norm, alpha)
        check(load(rebuilt/"manifest.json") == manifest, "sigma freeze differs from train inputs")
    check(tuple(manifest["matched_controls"]) == CONTROLS, "need five matched P6 policies")
    for rel, digest in manifest["files"].items():
        check(sha(folder/rel) == digest, "changed sigma result: " + rel)
    extra = {}
    for name in SIGMA:
        spec = load(folder/"candidate_policies"/(name+".json"))
        bits = spec["activation_bits_by_call"]
        check(spec["canonical_id"] == name and spec["status"] == "frozen"
              and bits.count(8) == 12 and bits not in extra.values() and bits not in arms.values(),
              "unexpected or duplicate sigma policy")
        extra[name] = bits
    return extra


def prepare(args):
    hashes, arms, raw, norm = m4_sigma.inputs(args)
    alpha = cosine_alpha_bar(1000, "cpu").numpy()
    hashes.update(generator=sha(Path(m4_sigma.__file__)), scheduler=sha(Path(inspect.getfile(cosine_alpha_bar))),
                  alpha_bar=hashlib.sha256(alpha.tobytes()).hexdigest())
    extra = schedules(args.sigma, hashes, arms, raw, norm, alpha)
    args.plan = args.prepared/"m42-plan/policies.json"
    args.cases = args.prepared/"cases.json"
    args.fp = args.trial/"run/selected_fp.pt"
    args.weights = args.trial/"w4-g64/model/weights_w4.pt"
    args.calibration = args.profile/"activation_calibration.json"
    old = load(args.prepared/"inputs.json")
    plan = load(args.plan)
    check(sha(args.cases) == old["cases"] == plan["cases_sha256"], "changed validation list")
    paired.source(args, plan)
    cases = load(args.cases)
    counts = [(len({c["group"] for c in group}), len(group), sum(len(c["rois"]) for c in group))
              for group in (cases, [c for c in cases if c["cohort"] == "additional"])]
    check(counts == [(18, 157, 377), (15, 131, 340)], "unexpected validation cohort")
    return old, {**extra, **arms}, cases, extra


def initialize(args, hashes, arms, cases):
    """Copy verified archives into a new run. Never append to the old replay or link files."""
    out = args.out
    check(not out.exists(), "use an empty new run path")
    old = args.reuse
    before = sha(old/"replay.jsonl")
    _, records, counts = m42_report.audit(args.prepared, old, partial=True)
    check(load(old/"arms.json") == {k: v for k, v in arms.items() if k not in SIGMA},
          "legacy run has different schedules")
    check((old/"replay.jsonl").read_bytes().endswith(b"\n")
          and before == sha(old/"replay.jsonl"), "incomplete or changing legacy replay")
    out.mkdir(parents=True)
    write_json(out/"arms.json", arms)
    write_json(out/"inputs.json", hashes)
    write_json(out/"extension.json", dict(sigma=sha(args.sigma/"manifest.json"),
               reused_replay=before, reused_pairs=counts[-1]["completed_pairs"],
               primary="P4_minus_mean_P6", original="C12_minus_mean_R12",
               cohorts="additional primary, pilot and combined secondary",
               controls=list(CONTROLS), bootstrap_repeats=10000, bootstrap_seed=1))
    for name in arms:
        (out/name).mkdir()
    for i, verified in records.items():
        if verified:
            copyfile(old/f"{i}.npy", out/f"{i}.npy")
            for name in verified:
                copyfile(old/name/f"{i}.npz", out/name/f"{i}.npz")
    copyfile(old/"replay.jsonl", out/"replay.jsonl")
    check(sha(out/"replay.jsonl") == before, "legacy replay changed during copy")
    print("Verified and copied", counts[-1]["completed_pairs"], "legacy pairs", flush=True)


def main():
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "progress", "run", "score"])
    for key in ("profile", "previous", "prepared", "trial", "manifest", "protocol", "sigma", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    for key in ("reuse", "data-root", "results"):
        parser.add_argument("--"+key, type=Path)
    args = parser.parse_args()
    hashes, arms, cases, extra = prepare(args)
    args.resume = True
    args.execute = args.action == "run"
    if args.action == "init":
        check(args.reuse is not None, "need the original run for reuse")
        m42_runner.reconstruct(args, hashes, arms, cases)
        initialize(args, hashes, arms, cases)
    check(load(args.out/"extension.json")["sigma"] == sha(args.sigma/"manifest.json"),
          "different frozen sigma manifest")
    def audit(partial):
        _, data, counts = m42_report.audit(args.prepared, args.out, partial=partial, sigma_arms=extra)
        print("Verified", counts[-1], flush=True)
        return data, counts
    data, counts = audit(args.action != "score")
    if args.action in ("init", "progress"):
        return
    check(args.results and not args.results.exists(), "provide a new --results folder")
    if args.execute:
        m42_runner.reconstruct(args, hashes, arms, cases)
        data, counts = audit(False)
    from .m42_sigma_eval import evaluate
    evaluate(args.out, args.results, cases, arms, data, counts)


if __name__ == "__main__":
    main()
