"""Plot the M4-1 rankings and case agreement from an analysis directory."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def plot(folder):
    rows = read_csv(folder / "rankings.csv")
    details = read_csv(folder / "case_ranks.csv")
    curve = read_csv(folder / "cumulative.csv")
    stats = json.loads((folder / "summary.json").read_text())
    budget = stats["budget"]
    idx = np.arange(1, len(rows) + 1)
    gains = np.array([float(r["sse_gain"]) for r in rows])
    ranks = np.array([int(r["sse_rank"]) for r in rows])
    boundary = stats["stages"]["coarse"]["calls"]
    marks = ranks <= budget
    blue, teal, red = "#30689c", "#008273", "#d14c25"
    colors = np.where(idx <= boundary, blue, teal)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlepad": 12, "font.size": 10,
                         "axes.edgecolor": "#9fb2bf", "text.color": "#183550"})
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(13, 8.4))
    fig.subplots_adjust(left=.075, bottom=.10, top=.85, right=.97, wspace=.23, hspace=.47)
    fig.text(.045, .94, "M4-1   /   Activation sensitivity on the W4 reference trajectory",
             size=18, weight="bold")
    fig.text(.045, .90, f"{stats['cases']} calibration cases   •   {len(rows)} calls   •   "
             f"{budget} calls selected by mean reduction in squared error   •   Call numbers start at 1")
    for ax in (a, b, c, d):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e9ed", lw=.7)
    a.set_title("A    Mean squared L2 gain per call", loc="left")
    for label, mask, color in [("Coarse", idx <= boundary, blue), ("Refine", idx > boundary, teal)]:
        a.plot(idx[mask], gains[mask], color=color, lw=1.5, label=label)
    a.scatter(idx[marks], gains[marks], color=red, s=23, label=f"Top {budget}", zorder=3)
    a.axvline(boundary+.5, color="#8097aa", lw=1, ls="--")
    a.set(xlabel="Call number", ylabel="Mean of E4 − E8", xlim=(0, len(idx)+1))
    a.legend(loc="best", frameon=False)

    previous = np.array([int(r["old_relative_rank"]) for r in rows])
    b.plot(idx, idx, ls="--", lw=1, color="#8599a7")
    b.scatter(previous, ranks, s=18, c=colors, alpha=.8)
    b.scatter(previous[marks], ranks[marks], facecolors="none", edgecolors=red, s=60)
    b.set(xlabel="A4 trajectory · relative L2 rank", ylabel="W4 reference · squared L2 rank")
    rho = stats["comparisons"]["old_relative_vs_sse"]["spearman"]
    label = f"   ·   Spearman ρ = {rho:.3f}" if rho is not None else ""
    b.set_title("B    Previous and current ranks" + label, loc="left")
    c.set_title("C    Cumulative share of positive gain", loc="left")
    if stats["total_positive_gain"] > 0:
        values = [float(r["share"])*100 for r in curve]
        c.plot(idx, values, color=blue, lw=2)
        y = values[budget-1]
        c.axvline(budget, color=red, ls="--", lw=1)
        c.scatter([budget], [y], color=red, zorder=3)
        c.annotate(f"Top {budget}   {y:.2f}%", (budget, y), xytext=(10, -18),
                   textcoords="offset points", color=red, weight="bold")
    c.set(xlabel="Calls ranked by gain", ylabel="Cumulative share (%)", ylim=(0, 104))
    d.set_title(f"D    Rank of each selected call by case", loc="left")
    cols = list(dict.fromkeys(r["train_index"] for r in details))
    lookup = {(r["train_index"], int(r["call_number"])): int(r["rank"]) for r in details}
    calls = [int(r["call_number"]) for r in curve[:budget]]
    data = [[lookup[col, j] for j in calls] for col in cols]
    d.grid(False)
    d.imshow(np.where(np.array(data) <= budget, 1., 0.), cmap="BuGn", vmin=-.1, vmax=1.3, aspect="auto")
    d.set_xticks(range(len(calls)), calls)
    d.set_yticks(range(len(cols)), [f"Train {i}" for i in cols])
    d.set_xlabel(f"Call number in pooled rank order   •   Green = case top {budget}")
    for i, row in enumerate(data):
        for j, value in enumerate(row):
            d.text(j, i, str(value), ha="center", va="center", color="white" if value <= budget else "#183550")
    fig.savefig(folder / "sensitivity.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    plot(parser.parse_args().analysis)
