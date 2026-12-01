#!/usr/bin/env python3
"""Generate deterministic task tables for the final cluster experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parent
DEFAULT_DESIGN = ROOT.parent / "config/design.json"
MAX_ARRAY_TASKS = 1000


def load_design(path: Path) -> dict[str, Any]:
    design = json.loads(path.read_text(encoding="utf-8"))
    validate_design(design)
    return design


def validate_design(design: dict[str, Any]) -> None:
    datasets = design["datasets"]["dlcc"] + design["datasets"]["external"]
    walkers = design["walkers"]
    names = [walker["name"] for walker in walkers]
    assert len(datasets) == 16 and len(set(datasets)) == 16
    assert len(walkers) == 15 and len(set(names)) == 15
    assert design["master_seeds"] == [42, 43, 44, 45, 46]
    assert design["walk"]["budgets"] == [4, 20, 100, 500, 1000]
    assert design["walk"]["external_only_budgets"] == [500, 1000]
    assert design["word2vec"]["vector_size"] == 512
    assert design["word2vec"]["workers"] == 4
    assert design["word2vec"]["negative"] == 5
    assert design["dimension_ablation"]["vector_sizes"] == [32, 64, 128, 256, 512]
    assert names[0] == "random"
    assert design["corpus_modes"] == ["native", "random_matched"]


def stable_id(*values: object) -> str:
    material = "\0".join(map(str, values)).encode("utf-8")
    return hashlib.sha256(material).hexdigest()[:16]


def priority(dataset: str, budget: int, seed: int) -> str:
    """Return the operational wave without changing the frozen design.

    Keeping each budget in its own wave lets us observe throughput and failure
    rates before committing the substantially more expensive next budget.
    ``dataset`` remains in the signature so task generation stays explicit,
    even though every dataset receives the same budget ordering.
    """
    del dataset
    return f"S{seed}_B{budget:04d}"


def resource_class(dataset: str, budget: int, family: str) -> str:
    # TC04 and AM showed dataset-driven peak memory in the pilot/main launch.
    # Keep every walker for those graphs in the same conservative class.
    if dataset in {"tc04", "AM"} or budget >= 500:
        return "large"
    if dataset.startswith("tc") or budget >= 100:
        return "medium"
    return "small"


def dataset_enabled_for_budget(design: dict[str, Any], dataset: str, budget: int) -> bool:
    if budget not in design["walk"]["external_only_budgets"]:
        return True
    return dataset in set(design["datasets"]["external"])


def extraction_tasks(design: dict[str, Any]) -> list[dict[str, object]]:
    datasets = design["datasets"]["dlcc"] + design["datasets"]["external"]
    rows: list[dict[str, object]] = []
    for dataset in datasets:
        for seed in design["master_seeds"]:
            for budget in design["walk"]["budgets"]:
                if not dataset_enabled_for_budget(design, dataset, budget):
                    continue
                for walker in design["walkers"]:
                    rows.append(
                        {
                            "task_id": stable_id("extract", dataset, seed, budget, walker["name"]),
                            "stage": "extract",
                            "priority": priority(dataset, budget, seed),
                            "resource_class": resource_class(dataset, budget, walker["family"]),
                            "dataset": dataset,
                            "master_seed": seed,
                            "budget": budget,
                            "walker": walker["name"],
                            "vector_size": "",
                            "corpus_mode": "native",
                        }
                    )
    return rows


def training_tasks(design: dict[str, Any]) -> list[dict[str, object]]:
    datasets = design["datasets"]["dlcc"] + design["datasets"]["external"]
    rows: list[dict[str, object]] = []
    for dataset in datasets:
        for seed in design["master_seeds"]:
            for budget in design["walk"]["budgets"]:
                if not dataset_enabled_for_budget(design, dataset, budget):
                    continue
                for walker in design["walkers"]:
                    modes = ["native"] if walker["name"] == "random" else design["corpus_modes"]
                    for mode in modes:
                        rows.append(
                            {
                                "task_id": stable_id("train", dataset, seed, budget, walker["name"], 512, mode),
                                "stage": "train_main",
                                "priority": priority(dataset, budget, seed),
                                "resource_class": resource_class(dataset, budget, walker["family"]),
                                "dataset": dataset,
                                "master_seed": seed,
                                "budget": budget,
                                "walker": walker["name"],
                                "vector_size": 512,
                                "corpus_mode": mode,
                            }
                        )
    return rows


def dimension_tasks(design: dict[str, Any]) -> list[dict[str, object]]:
    datasets = design["datasets"]["dlcc"] + design["datasets"]["external"]
    ablation = design["dimension_ablation"]
    sizes = [size for size in ablation["vector_sizes"] if size != design["word2vec"]["vector_size"]]
    rows: list[dict[str, object]] = []
    for dataset in datasets:
        for seed in ablation["master_seeds"]:
            for walker in design["walkers"]:
                modes = ["native"] if walker["name"] == "random" else design["corpus_modes"]
                for size in sizes:
                    for mode in modes:
                        rows.append(
                            {
                                "task_id": stable_id("dimension", dataset, seed, ablation["budget"], walker["name"], size, mode),
                                "stage": "train_dimension",
                                "priority": f"S{seed}_DIM",
                                "resource_class": resource_class(dataset, ablation["budget"], walker["family"]),
                                "dataset": dataset,
                                "master_seed": seed,
                                "budget": ablation["budget"],
                                "walker": walker["name"],
                                "vector_size": size,
                                "corpus_mode": mode,
                            }
                        )
    return rows


FIELDS = (
    "task_id", "stage", "priority", "resource_class", "dataset",
    "master_seed", "budget", "walker", "vector_size", "corpus_mode",
)


def write_table(path: Path, rows: Iterable[dict[str, object]]) -> int:
    materialized = list(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(materialized)
    return len(materialized)


def write_chunks(output: Path, rows: list[dict[str, object]]) -> list[dict[str, object]]:
    chunks: list[dict[str, object]] = []
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (str(row["stage"]), str(row["priority"]), str(row["resource_class"]))
        grouped.setdefault(key, []).append(row)
    chunk_dir = output / "arrays"
    chunk_dir.mkdir()
    for key in sorted(grouped):
        stage, task_priority, resources = key
        group = grouped[key]
        for offset in range(0, len(group), MAX_ARRAY_TASKS):
            part = group[offset : offset + MAX_ARRAY_TASKS]
            index = offset // MAX_ARRAY_TASKS
            name = f"{stage}__{task_priority}__{resources}__{index:02d}.tsv"
            write_table(chunk_dir / name, part)
            chunks.append({"file": name, "tasks": len(part), "stage": stage, "priority": task_priority, "resource_class": resources})
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design = load_design(args.design)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite plan directory: {args.output}")
    args.output.mkdir(parents=True)
    extract = extraction_tasks(design)
    train = training_tasks(design)
    dimensions = dimension_tasks(design)
    counts = {
        "extraction_tasks": write_table(args.output / "extraction_tasks.tsv", extract),
        "main_training_tasks": write_table(args.output / "main_training_tasks.tsv", train),
        "dimension_training_tasks": write_table(args.output / "dimension_training_tasks.tsv", dimensions),
    }
    all_rows = extract + train + dimensions
    chunks = write_chunks(args.output, all_rows)
    manifest = {
        "design_id": design["design_id"],
        "design_sha256": hashlib.sha256(args.design.read_bytes()).hexdigest(),
        "counts": counts,
        "total_tasks": sum(counts.values()),
        "array_chunks": chunks,
    }
    (args.output / "plan_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
