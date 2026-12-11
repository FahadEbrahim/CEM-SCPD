#!/usr/bin/env python3
"""Measure AUROC and average precision from newly scored code pairs."""

import argparse
import gzip
import csv
import math
import sys
from collections import Counter
from itertools import groupby
from operator import itemgetter
from pathlib import Path


METRICS = {
    "CodeBLEU": "metric_codebleu",
    "CB-Dataflow": "metric_codebleu_dataflow",
    "CB-Ngram": "metric_codebleu_ngram",
    "CB-Syntax": "metric_codebleu_syntax",
    "CB-Wngram": "metric_codebleu_weighted_ngram",
    "CrystalBLEU": "metric_crystalbleu",
    "RUBY": "metric_ruby_string",
    "TSED": "metric_tsed",
    "CodeBERTScore": "metric_codebertscore",
    "FusionTop3": "metric_fusion_top3",
    "JPlag": "metric_jplag",
    "Dolos": "metric_dolos",
}
CORE = ("dataset", "split", "labels", "plag_level")
FIELDS = (*CORE, *METRICS.values())
LEVELS = tuple(f"L{index}" for index in range(1, 7))
DATASETS = ("conplag1", "conplag2", "irplag")


def read_scores(path, fields=FIELDS):
    open_csv = gzip.open if path.suffix == ".gz" else open
    with open_csv(path, "rt", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = set(fields) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing score columns in {path}: {sorted(missing)}")
        return [{key: row[key] for key in fields} for row in reader]


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def present_scores(rows, metric):
    for row in rows:
        raw = row[metric].strip()
        if raw and math.isfinite(score := float(raw)):
            yield score, int(row["labels"])


def ranking(scores):
    """Combine tied thresholds, integrate ROC trapezoids and sum the AP steps."""
    positives = sum(label for _, label in scores)
    negatives = len(scores) - positives
    if not positives or not negatives:
        raise ValueError("A ranking requires both classes.")
    tpr, fpr, precision = [0.0], [0.0], [1.0]
    auroc, average_precision = 0.0, 0.0
    hits = misses = 0
    for _, group in groupby(sorted(scores, reverse=True), key=itemgetter(0)):
        labels = [label for _, label in group]
        hits += sum(labels)
        misses += len(labels) - sum(labels)
        tpr.append(hits / positives)
        fpr.append(misses / negatives)
        precision.append(hits / (hits + misses))
        auroc += (fpr[-1] - fpr[-2]) * (tpr[-1] + tpr[-2]) / 2
        average_precision += (tpr[-1] - tpr[-2]) * precision[-1]
    return {"n_pos": positives, "n_neg": negatives, "auroc": auroc, "ap": average_precision}, (fpr, tpr, precision)


def groups(rows):
    yield "pooled", "all", rows
    for dataset in DATASETS:
        yield "dataset", dataset, [row for row in rows if row["dataset"] == dataset]
    negatives = [row for row in rows if row["labels"] == "0"]
    for level in LEVELS:
        positives = [row for row in rows if row["labels"] == "1" and row["plag_level"] == level]
        yield "level", level, positives + negatives


def evaluate(variants, metric_columns=METRICS):
    results, curves, counts = [], [], []
    for variant, rows in variants.items():
        split_counts = Counter(tuple(row[key] for key in CORE) for row in rows)
        counts.extend(
            {"variant": variant, **dict(zip(CORE, membership)), "n_pairs": number}
            for membership, number in sorted(split_counts.items())
        )
        for scope, group, subset in groups(rows):
            for name, column in metric_columns.items():
                scores = list(present_scores(subset, column))
                if len({label for _, label in scores}) < 2:
                    continue
                metrics, (fpr, tpr, precision) = ranking(scores)
                key = {"variant": variant, "scope": scope, "group": group, "metric": name}
                results.append({**key, **metrics})
                if scope == "pooled":
                    curves.extend(
                        {"variant": variant, "metric": name, "fpr": x, "tpr": y, "precision": p}
                        for x, y, p in zip(fpr, tpr, precision)
                    )
    return results, curves, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("results/raw/full_pairs_labeled_metrics.csv"))
    parser.add_argument("--preprocessed", type=Path, default=Path("results/preprocessed/full_pairs_labeled_metrics.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/evaluation"))
    args = parser.parse_args()

    variants = {
        "raw": read_scores(args.raw),
        "preprocessed": read_scores(args.preprocessed),
    }
    memberships = [
        [tuple(row[key] for key in CORE) for row in rows] for rows in variants.values()
    ]
    if memberships[0] != memberships[1]:
        raise ValueError("Score files must contain the same pairs in the same order.")

    rankings, curves, counts = evaluate(variants)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "ranking.csv",
              ("variant", "scope", "group", "metric", "n_pos", "n_neg", "auroc", "ap"), rankings)
    write_csv(args.out / "curves.csv", ("variant", "metric", "fpr", "tpr", "precision"), curves)
    write_csv(args.out / "dataset_counts.csv", ("variant", *CORE, "n_pairs"), counts)


if __name__ == "__main__":
    csv.field_size_limit(sys.maxsize)
    main()
