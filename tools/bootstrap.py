#!/usr/bin/env python3
"""Recompute the April study's pooled and paired bootstrap intervals."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from evaluate import DATASETS, METRICS, ranking, read_scores, write_csv


FOCAL_METRICS = ("FusionTop3", "CrystalBLEU", "CodeBLEU", "RUBY")
POOLED_METRICS = (*FOCAL_METRICS, "Dolos", "JPlag")
STUDY_METRICS = (
    "CodeBLEU", "CB-Ngram", "CB-Wngram", "CB-Syntax", "CB-Dataflow",
    "CrystalBLEU", "RUBY", "CodeBERTScore", "TSED", "Dolos", "JPlag", "FusionTop3",
)
ANALYSIS_METRICS = (
    "FusionTop3", "CodeBLEU", "CrystalBLEU", "RUBY", "TSED", "CodeBERTScore", "Dolos", "JPlag",
)


def complete_pairs(rows, metrics):
    columns = [METRICS[name] for name in metrics]
    labels = np.array([int(row["labels"]) for row in rows])
    scores = np.array([[float(row[column] or "nan") for row in rows] for column in columns])
    mask = np.isfinite(scores).all(axis=0)
    return labels[mask], scores[:, mask]


def bootstrap_measures(labels, scores, samples, rng):
    """Reuse the same row resample across metrics for paired comparisons."""
    size = len(labels)
    orders = np.argsort(-scores, axis=1, kind="stable")
    threshold_groups = [np.r_[0, np.flatnonzero(np.diff(score[order])) + 1] for score, order in zip(scores, orders)]
    estimates = np.full((len(scores), 2, samples), np.nan)
    for start in range(0, samples, 64):
        batch = min(64, samples - start)
        indices = rng.integers(size, size=(batch, size)) + size * np.arange(batch)[:, None]
        counts = np.bincount(indices.ravel(), minlength=batch * size).reshape(batch, size)
        for index, (order, threshold_starts) in enumerate(zip(orders, threshold_groups)):
            sorted_labels = labels[order]
            grouped_positive = np.add.reduceat(counts[:, order] * sorted_labels, threshold_starts, axis=1)
            grouped_negative = np.add.reduceat(counts[:, order] * (1 - sorted_labels), threshold_starts, axis=1)
            tp = np.cumsum(grouped_positive, axis=1)
            fp = np.cumsum(grouped_negative, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                tpr = tp / tp[:, -1:]
                fpr_step = grouped_negative / fp[:, -1:]
                previous_tpr = np.pad(tpr[:, :-1], ((0, 0), (1, 0)))
                area = np.sum(fpr_step * (tpr + previous_tpr) / 2, axis=1)
                precision = np.divide(tp, tp + fp, where=(tp + fp) > 0, out=np.zeros_like(tp, dtype=float))
                ap = np.sum((tpr - previous_tpr) * precision, axis=1)
            estimates[index, :, start:start + batch] = np.stack((area, ap))
    return estimates


def bounds(values):
    return np.nanpercentile(values, (2.5, 97.5)).tolist()


def point_estimates(labels, scores):
    return [ranking(list(zip(metric_scores, labels)))[0] for metric_scores in scores]


def pooled_interval_rows(variant, rows, samples, seed):
    for name in POOLED_METRICS:
        labels, scores = complete_pairs(rows, (name,))
        measures = point_estimates(labels, scores)[0]
        seed_offset = len(DATASETS) * 1000 + STUDY_METRICS.index(name) * 31
        auroc = bootstrap_measures(labels, scores, samples, np.random.default_rng(seed + seed_offset + 123))[0, 0]
        ap = bootstrap_measures(labels, scores, samples, np.random.default_rng(seed + seed_offset + 321))[0, 1]
        auroc_low, auroc_high = bounds(auroc)
        ap_low, ap_high = bounds(ap)
        yield {
            "variant": variant, "metric": name, "n_pairs": len(labels),
            "auroc": measures["auroc"], "auroc_ci_low": auroc_low, "auroc_ci_high": auroc_high,
            "ap": measures["ap"], "ap_ci_low": ap_low, "ap_ci_high": ap_high,
        }


def paired_interval_rows(variant, rows, samples, seed):
    # The original analysis advances one generator across all ordered comparisons.
    rng = np.random.default_rng(seed)
    found = {}
    for name, baseline in combinations(ANALYSIS_METRICS, 2):
        labels, scores = complete_pairs(rows, (name, baseline))
        if len(np.unique(labels)) < 2:
            continue
        if baseline != "Dolos" or name not in FOCAL_METRICS:
            for start in range(0, samples, 64):
                rng.integers(len(labels), size=(min(64, samples - start), len(labels)))
            continue
        first, second = point_estimates(labels, scores)
        first_dist, second_dist = bootstrap_measures(labels, scores, samples, rng)[:, 0]
        low, high = bounds(first_dist - second_dist)
        found[name] = {
            "variant": variant, "metric": name, "baseline": "Dolos", "n_pairs": len(labels),
            "delta_auroc": first["auroc"] - second["auroc"], "ci_low": low, "ci_high": high,
        }
    for name in FOCAL_METRICS:
        yield found[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("results/raw/full_pairs_labeled_metrics.csv"))
    parser.add_argument("--preprocessed", type=Path, default=Path("results/preprocessed/full_pairs_labeled_metrics.csv"))
    parser.add_argument("--samples", type=int, help="Override both historical sample counts")
    parser.add_argument("--seed", type=int, default=42, help="Base seed for the pooled study")
    parser.add_argument("--paired-seed", type=int, default=77, help="Initial seed for the paired analysis")
    parser.add_argument("--out", type=Path, default=Path("results/evaluation"))
    args = parser.parse_args()
    if args.samples is not None and args.samples < 1:
        parser.error("--samples must be positive.")
    pooled_samples = 350 if args.samples is None else args.samples
    paired_samples = 2000 if args.samples is None else args.samples
    args.out.mkdir(parents=True, exist_ok=True)
    intervals, paired = [], []
    for variant, path in (("raw", args.raw), ("preprocessed", args.preprocessed)):
        rows = read_scores(path)
        intervals.extend(pooled_interval_rows(variant, rows, pooled_samples, args.seed))
        paired.extend(paired_interval_rows(variant, rows, paired_samples, args.paired_seed))
    write_csv(args.out / "pooled_bootstrap.csv", tuple(intervals[0]), intervals)
    write_csv(args.out / "paired_dolos_bootstrap.csv", tuple(paired[0]), paired)
    print(f"Pooled intervals used {pooled_samples} resamples and base seed {args.seed}.")
    print(f"Paired intervals used {paired_samples} resamples and initial seed {args.paired_seed}.")


if __name__ == "__main__":
    import csv
    import sys

    csv.field_size_limit(sys.maxsize)
    main()
