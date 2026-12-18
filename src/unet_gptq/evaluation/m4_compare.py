"""Compare frozen B1 with paired B0, seeded B2/B3 controls and optional fixed B4."""
import argparse
from pathlib import Path
from statistics import fmean

from unet_gptq.evaluation.m4_plan import SEEDS, calls, schedules
from unet_gptq.evaluation.paired import check, contrast, inputs, load, save, scores, source


def verify_plan(plan):
    bits = plan["activation_bits_by_call"]
    previous = plan.get("b4_calls_zero_based")
    check((previous is not None) == bool(plan.get("previous_policy_sha256")), "B4 provenance mismatch")
    check(plan["calls"] == calls() and plan["seeds"] == list(SEEDS)
          and bits == schedules(plan["b1_calls_zero_based"], previous), "policy mismatch")
    return bits


def seed_mean(replicates):
    """Average each metric at the same slice or ROI across all control seeds."""
    check(len(replicates) == len(SEEDS), "incomplete controls")
    result = {}
    for key, sample in replicates[0].items():
        avg = {}
        for metric in sample:
            vals = [rep[key][metric] for rep in replicates]
            avg[metric] = None if None in vals else fmean(vals)
        result[key] = avg
    return result


def run(args):
    plan = load(args.plan)
    policies = verify_plan(plan)
    target = source(args, plan)
    files = [args.manifest, args.protocol, args.cases, args.plan]
    arms = {}
    for name in policies:
        if name == "B0":
            continue  # Each paired CSV already contains its B0 measurements.
        folder = args.scores / name
        data = scores(folder, target, plan, name)
        baseline = {k: {field: value for field, value in row.items() if field != "right"}
                    for k, row in data.items()}
        if not arms:
            common = baseline
        check(baseline == common, f"changed B0, ZF, ROI or sampling conditions in {name}")
        arms[name] = data
        files.extend(folder / filename for filename in ("paired.csv", "slice_metrics.csv")
                     if (folder / filename).is_file())

    b1 = arms["B1"]
    rows = contrast({k: v["left"] for k, v in b1.items()}, b1, "B1_minus_B0")
    seeded = {}
    for name, data in arms.items():
        if name == "B1":
            continue
        control = {k: v["right"] for k, v in data.items()}
        rows.extend(contrast(control, b1, f"B1_minus_{name}"))
        if "_" in name:
            seeded.setdefault(name.split("_")[0], []).append(control)
    for policy, controls in seeded.items():
        rows.extend(contrast(seed_mean(controls), b1, f"B1_minus_mean_{policy}"))
    save(args.out, rows, files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs(parser)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True,
                        help="One roi_eval output directory per non-B0 schedule")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
