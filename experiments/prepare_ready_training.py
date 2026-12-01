#!/usr/bin/env python3
"""Create bounded training arrays containing only currently ready tasks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from generate_plan import FIELDS, MAX_ARRAY_TASKS, write_table


def corpus_dir(results: Path, row: dict[str, str], walker: str) -> Path:
    return results / "corpora" / row["dataset"].lower() / f"seed_{int(row['master_seed'])}" / f"budget_{int(row['budget']):04d}" / walker


def model_dir(results: Path, row: dict[str, str]) -> Path:
    return results / "models" / row["stage"] / row["dataset"].lower() / f"seed_{int(row['master_seed'])}" / f"budget_{int(row['budget']):04d}" / row["walker"] / f"dim_{int(row['vector_size'])}" / row["corpus_mode"]


def is_ready(results: Path, row: dict[str, str]) -> bool:
    if (model_dir(results, row) / "COMPLETED.json").is_file():
        return False
    if not (corpus_dir(results, row, row["walker"]) / "COMPLETED.json").is_file():
        return False
    if row["corpus_mode"] == "random_matched" and not (corpus_dir(results, row, "random") / "COMPLETED.json").is_file():
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-table", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--priorities", default="S42_B0004")
    parser.add_argument("--max-array-tasks", type=int, default=MAX_ARRAY_TASKS)
    args = parser.parse_args()
    if not 1 <= args.max_array_tasks <= MAX_ARRAY_TASKS:
        raise ValueError(f"--max-array-tasks must be between 1 and {MAX_ARRAY_TASKS}")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    priorities = {value.strip() for value in args.priorities.split(",") if value.strip()}
    ledger = args.results.parent / "manifests" / "submitted_training_task_ids.txt"
    submitted = set(ledger.read_text(encoding="utf-8").splitlines()) if ledger.is_file() else set()
    with args.source_table.open(encoding="utf-8", newline="") as handle:
        candidates = [row for row in csv.DictReader(handle, delimiter="\t") if row["priority"] in priorities]
    ready = [
        row for row in candidates
        if row["task_id"] not in submitted and is_ready(args.results, row)
    ]
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in ready:
        groups.setdefault((row["priority"], row["resource_class"]), []).append(row)
    arrays = []
    for (priority, resources), rows in sorted(groups.items()):
        for offset in range(0, len(rows), args.max_array_tasks):
            part = rows[offset : offset + args.max_array_tasks]
            name = f"ready__{priority}__{resources}__{offset // args.max_array_tasks:02d}.tsv"
            write_table(args.output / name, part)
            arrays.append({"file": name, "tasks": len(part), "priority": priority, "resource_class": resources})
    manifest = {
        "source_table": str(args.source_table.resolve()),
        "candidate_tasks": len(candidates),
        "already_submitted_tasks": sum(row["task_id"] in submitted for row in candidates),
        "ready_tasks": len(ready),
        "max_array_tasks": args.max_array_tasks,
        "arrays": arrays,
    }
    (args.output / "ready_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
