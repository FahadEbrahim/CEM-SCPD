#!/usr/bin/env python3
"""Regenerate pooled ROC and precision–recall figures from replayed curve points."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    curves = read_rows(args.results / "curves.csv")
    ranking = read_rows(args.results / "ranking.csv")
    pooled = {(row["variant"], row["metric"]): row for row in ranking if row["scope"] == "pooled"}
    args.out.mkdir(parents=True, exist_ok=True)
    for first, variant in ((2, "raw"), (4, "preprocessed")):
        metrics = [name for group, name in pooled if group == variant and not name.startswith("CB-")]
        if not metrics:
            continue
        for figure, chart, stat, axes in (
            (first, "roc", "auroc", ("fpr", "tpr", "False positive rate", "True positive rate")),
            (first + 1, "pr", "ap", ("tpr", "precision", "Recall", "Precision")),
        ):
            x, y, xlabel, ylabel = axes
            fig, ax = plt.subplots(figsize=(6.6, 4.7), layout="constrained")
            for method in sorted(metrics, key=lambda name: -float(pooled[variant, name][stat])):
                rows = [row for row in curves if row["variant"] == variant and row["metric"] == method]
                xx, yy = ([float(row[key]) for row in rows] for key in (x, y))
                score = float(pooled[variant, method][stat])
                if chart == "roc":
                    ax.plot(xx, yy, lw=1.35, label=f"{method} ({score:.3f})")
                else:
                    ax.step(xx, yy, where="pre", lw=1.35, label=f"{method} ({score:.3f})")
            if chart == "roc":
                ax.plot((0, 1), (0, 1), color="0.6", ls="--", lw=0.85)
            ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel=xlabel, ylabel=ylabel)
            ax.grid(alpha=0.16)
            ax.legend(loc="lower right", fontsize=8, ncols=2)
            fig.savefig(args.out / f"figure-{figure}-{variant}-{chart}.png", dpi=240)
            plt.close(fig)


if __name__ == "__main__":
    main()
