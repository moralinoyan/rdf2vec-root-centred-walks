#!/usr/bin/env python3
"""Validate completeness and aggregate final-study accuracies over seeds."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from prepare_ready_training import model_dir


GROUP_FIELDS = ("stage", "dataset", "budget", "walker", "vector_size", "corpus_mode")
PAIR_FIELDS = ("stage", "dataset", "budget", "walker", "vector_size", "corpus_mode")
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261119


def load_expected(table: Path) -> list[dict[str, str]]:
    with table.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_raw_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len({row["task_id"] for row in rows}) != len(rows):
        raise ValueError("Raw export contains duplicate task IDs")
    for row in rows:
        row["master_seed"] = int(row["master_seed"])
        for field in ("accuracy", "training_seconds", "classifier_seconds"):
            row[field] = float(row[field])
    return rows


def collect_results(results: Path, tables: list[Path]):
    expected = []
    for table in tables:
        expected.extend(load_expected(table))
    ids = [row["task_id"] for row in expected]
    if len(ids) != len(set(ids)):
        raise ValueError("Expected training tables contain duplicate task IDs")

    raw = []
    missing = []
    invalid = []
    for row in expected:
        directory = model_dir(results, row)
        completed = directory / "COMPLETED.json"
        result_path = directory / "result.json"
        if not completed.is_file() or not result_path.is_file():
            missing.append({**row, "expected_directory": str(directory)})
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("status") != "complete" or result.get("task", {}).get("task_id") != row["task_id"]:
            invalid.append({**row, "result_path": str(result_path)})
            continue
        raw.append(
            {
                **{field: row[field] for field in GROUP_FIELDS},
                "master_seed": int(row["master_seed"]),
                "accuracy": float(result["accuracy"]),
                "training_seconds": float(result["training_seconds"]),
                "classifier_seconds": float(result["classifier_seconds"]),
                "task_id": row["task_id"],
            }
        )

    return raw, expected, missing, invalid


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw-csv", type=Path, help="Aggregate the published per-run export")
    source.add_argument("--results", type=Path, help="Directory containing reproduced model results")
    parser.add_argument("--tables", type=Path, nargs="+", help="Expected task tables for --results")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.results) != bool(args.tables):
        parser.error("--results and --tables must be used together")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)

    if args.raw_csv:
        raw = load_raw_csv(args.raw_csv)
        expected, missing, invalid = raw, [], []
    else:
        raw, expected, missing, invalid = collect_results(args.results, args.tables)

    groups = defaultdict(list)
    for row in raw:
        groups[tuple(row[field] for field in GROUP_FIELDS)].append(row)
    summary = []
    for key, rows in sorted(groups.items()):
        accuracies = [row["accuracy"] for row in rows]
        summary.append(
            {
                **dict(zip(GROUP_FIELDS, key)),
                "seeds": "|".join(map(str, sorted(row["master_seed"] for row in rows))),
                "n_seeds": len(rows),
                "mean_accuracy": statistics.mean(accuracies),
                "sample_std_accuracy": statistics.stdev(accuracies) if len(accuracies) >= 2 else "",
                "population_std_accuracy": statistics.pstdev(accuracies),
                "min_accuracy": min(accuracies),
                "max_accuracy": max(accuracies),
                "total_training_seconds": sum(row["training_seconds"] for row in rows),
            }
        )

    baseline = {
        (
            row["stage"], row["dataset"], row["budget"], row["vector_size"],
            row["master_seed"],
        ): row["accuracy"]
        for row in raw
        if row["walker"] == "random" and row["corpus_mode"] == "native"
    }
    paired_raw = []
    for row in raw:
        if row["walker"] == "random":
            continue
        key = (
            row["stage"], row["dataset"], row["budget"], row["vector_size"],
            row["master_seed"],
        )
        if key not in baseline:
            continue
        paired_raw.append(
            {
                **{field: row[field] for field in PAIR_FIELDS},
                "master_seed": row["master_seed"],
                "walker_accuracy": row["accuracy"],
                "random_accuracy": baseline[key],
                "delta_accuracy": row["accuracy"] - baseline[key],
            }
        )
    paired_groups = defaultdict(list)
    for row in paired_raw:
        paired_groups[tuple(row[field] for field in PAIR_FIELDS)].append(row)
    paired_summary = []
    rng = random.Random(BOOTSTRAP_SEED)
    for key, rows in sorted(paired_groups.items()):
        deltas = [row["delta_accuracy"] for row in rows]
        # Five-seed cells repeatedly sample the same few tuples.
        sample_mean = lru_cache(maxsize=3125)(statistics.mean)
        bootstrapped = sorted(
            sample_mean(tuple(rng.choice(deltas) for _ in deltas))
            for _ in range(BOOTSTRAP_RESAMPLES)
        )
        paired_summary.append(
            {
                **dict(zip(PAIR_FIELDS, key)),
                "seeds": "|".join(map(str, sorted(row["master_seed"] for row in rows))),
                "n_pairs": len(rows),
                "mean_delta_accuracy": statistics.mean(deltas),
                "sample_std_delta": statistics.stdev(deltas) if len(deltas) >= 2 else "",
                "wins": sum(delta > 0 for delta in deltas),
                "ties": sum(delta == 0 for delta in deltas),
                "losses": sum(delta < 0 for delta in deltas),
                "bootstrap_95_low": bootstrapped[int(0.025 * BOOTSTRAP_RESAMPLES)],
                "bootstrap_95_high": bootstrapped[int(0.975 * BOOTSTRAP_RESAMPLES) - 1],
            }
        )

    write_csv(args.output / "raw_seed_results.csv", raw)
    write_csv(args.output / "accuracy_summary.csv", summary)
    write_csv(args.output / "paired_differences_raw.csv", paired_raw)
    write_csv(args.output / "paired_summary.csv", paired_summary)
    write_csv(args.output / "missing_tasks.csv", missing)
    write_csv(args.output / "invalid_tasks.csv", invalid)
    completeness = {
        "expected": len(expected),
        "complete": len(raw),
        "missing": len(missing),
        "invalid": len(invalid),
        "complete_fraction": len(raw) / len(expected) if expected else 1.0,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }
    (args.output / "completeness.json").write_text(json.dumps(completeness, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(completeness, indent=2))


if __name__ == "__main__":
    main()
