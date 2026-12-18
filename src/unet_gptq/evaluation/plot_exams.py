"""Plot M4-2 paired ROI effects, with one point per exam."""
import argparse
from pathlib import Path

from unet_gptq.evaluation.paired import check, read_csv


def plot(folder, comparison, cohort):
    import matplotlib.pyplot as plt
    def select(name):
        return [r for r in read_csv(folder/name) if r["comparison"] == comparison
                and r["metric"] == "roi_nmse" and r["cohort"] == cohort and r["label"] == r["size"] == "*"]
    values = sorted(float(r["delta"]) for r in select("exams.csv") if r["delta"])
    check(values, "no eligible exams")
    summary, = select("summary.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.axvline(0, color="0.55", lw=1)
    ax.scatter(values, range(1, len(values)+1), c=["#007b74" if x < 0 else "#ba4b34" for x in values])
    ax.axvline(float(summary["mean"]), color="#20446b", ls="--", label="Exam mean")
    if summary["ci_low"]:
        ax.axvspan(float(summary["ci_low"]), float(summary["ci_high"]), alpha=.12, label="95% paired interval")
    ax.set(title=f"{comparison} · {cohort}", xlabel="ROI magnitude NMSE difference", ylabel="Exam rank")
    ax.legend()
    with (folder/f"{comparison}-{cohort}.png").open("xb") as f:
        fig.savefig(f, format="png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--comparison", default="C12_minus_mean_R12")
    parser.add_argument("--cohort", default="additional")
    args = parser.parse_args()
    plot(args.folder, args.comparison, args.cohort)
