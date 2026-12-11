"""Recompute the April JPlag and Dolos ranking results."""

import argparse
import csv
import hashlib
import json
import math
import sys
from functools import partial
from pathlib import Path

from evaluate import CORE, DATASETS, METRICS, evaluate, read_scores, write_csv

ROOT = Path(__file__).resolve().parents[1]
BASELINES = {name: METRICS[name] for name in ("JPlag", "Dolos")}
FIELDS = (*CORE, *BASELINES.values())
JAR_SHA256 = "632b080941b3da09ce0692be5ce4a3010e85c0efd31e3359ccfbc11e734729e4"


def score_pairs(args):
    import run as score

    with args.jplag_jar.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != JAR_SHA256:
            raise ValueError("Expected the pinned JPlag 5.0.0 JAR")
    runners = score.resolve_external_similarity_runners(
        include_dolos=True, include_jplag=True, dolos_command=args.dolos,
        dolos_timeout_sec=20, external_max_chars=12000, jplag_command="jplag",
        jplag_jar=args.jplag_jar, jplag_timeout_sec=30, jplag_min_tokens=3,
    )
    if not runners.dolos_cmd or runners.dolos_version != "Dolos v2.7.1":
        raise ValueError(f"Expected Dolos 2.7.1, got {runners.dolos_version}")
    if not runners.jplag_runner:
        raise ValueError(runners.jplag_reason)
    data = score.assign_levels_manual_only(score.load_all_datasets(args.dataset_root, list(DATASETS)))
    left, right = (data[field].tolist() for field in ("code_1", "code_2"))
    for name, scorer in (("JPlag", score.compute_jplag_metric), ("Dolos", score.compute_dolos_metric)):
        scores = score.compute_external_metric_series(left, right, name, partial(scorer, runners=runners),
                                                      external_workers=args.workers)
        data[BASELINES[name]] = scores
        unscored = sum(not math.isfinite(value) for value in scores)
        print(f"{name}: {unscored}/{len(scores)} pairs returned no score")
        if unscored == len(scores):
            raise ValueError(f"{name} returned no usable scores")
    data.loc[:, list(FIELDS)].to_csv(args.out / "scores.csv", index=False)
    return read_scores(args.out / "scores.csv", FIELDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--scores", type=Path, help="Read external scores previously generated on raw code.")
    source.add_argument("--jplag-jar", type=Path, help="Invoke both tools using the pinned JPlag 5.0.0 JAR.")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset")
    parser.add_argument("--dolos", default="dolos", help="Dolos 2.7.1 executable for fresh scoring.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = score_pairs(args) if args.jplag_jar else read_scores(args.scores, FIELDS)
    rankings, curves, counts = evaluate({"raw": rows, "preprocessed": rows}, BASELINES)
    write_csv(args.out / "ranking.csv", ("variant", "scope", "group", "metric", "n_pos", "n_neg", "auroc", "ap"), rankings)
    write_csv(args.out / "curves.csv", ("variant", "metric", "fpr", "tpr", "precision"), curves)
    write_csv(args.out / "dataset_counts.csv", ("variant", *CORE, "n_pairs"), counts)
    (args.out / "run.json").write_text(json.dumps({
        "provenance": "fresh raw-code scoring" if args.jplag_jar else "replay from saved raw-code scores",
        "pairs_per_variant": len(rows),
    }, indent=2) + "\n")
    print(f"Evaluated {len(rows)} pairs per variant.")


if __name__ == "__main__":
    csv.field_size_limit(sys.maxsize)
    main()
