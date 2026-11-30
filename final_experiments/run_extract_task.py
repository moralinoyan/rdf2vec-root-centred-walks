#!/usr/bin/env python3
"""Execute one streaming corpus-extraction task from a generated TSV table."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import os
import shutil
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable


REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = REPOSITORY / "1experiments/scripts"
for package_root in (
    REPOSITORY / "pyRDF2Vec",
    REPOSITORY / "dl-evaluation-framework",
    SCRIPT_ROOT,
):
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))

from frozen_design import derive_seed  # noqa: E402
from pyrdf2vec.graphs import Vertex  # noqa: E402
from run_confirmatory_study import (  # noqa: E402
    Variant,
    load_entities,
    load_graph,
    make_walker,
    maximum_context_pairs,
    pack_multi_length_sentences,
    sha256_file,
    utc_now,
)
from run_external_validation import labelled_entities  # noqa: E402


def read_task(path: Path, index: int) -> dict[str, str]:
    if index < 0:
        raise ValueError("array index must be non-negative")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        for current, row in enumerate(rows):
            if current == index:
                if row["stage"] != "extract":
                    raise ValueError(f"Expected extraction task, got {row['stage']}")
                return row
    raise IndexError(f"Task index {index} is outside {path}")


def load_design(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def variant_for(design: dict[str, Any], name: str) -> Variant:
    matches = [walker for walker in design["walkers"] if walker["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"Unknown or duplicate walker: {name}")
    walker = matches[0]
    family = walker["family"]
    if family == "random":
        return Variant(name, None)
    if family == "restart":
        return Variant(name, walker["restart_probability"])
    if family == "lookahead2":
        return Variant(
            name,
            walker["restart_probability"],
            strategy="residual_novelty_restart",
            residual_lookahead=walker["lookahead"],
        )
    if family == "path_count":
        return Variant(
            name,
            None,
            strategy="path_count_multi_length",
            path_count_alpha=float(walker["alpha"]),
            multi_length_packing=walker["packing"],
        )
    if family == "ngram":
        return Variant(
            name,
            None,
            strategy="ngram",
            ngram_grams=int(walker["grams"]),
            ngram_wildcards=int(walker["wildcards"]),
        )
    if family == "community":
        return Variant(name, None, strategy="community")
    raise ValueError(f"Unsupported final walker family: {family}")


def dataset_paths(repository: Path, design: dict[str, Any], dataset: str):
    if dataset in design["datasets"]["dlcc"]:
        root = repository / "DL-TC-Generator/results/v1/synthetic_ontology" / dataset / "synthetic_ontology"
        return root / "graph.nt", load_entities(root / "dgl-ke-graph/data/entities.dict")
    if dataset in design["datasets"]["external"]:
        root = repository / "data/LOD_ML_Datasets" / dataset / "prepared"
        return root / "graph_clean.nt", labelled_entities(root)
    raise ValueError(f"Dataset is not frozen: {dataset}")


def stage_graph(graph_path: Path) -> Path:
    scratch = os.environ.get("TMPDIR")
    if not scratch:
        return graph_path
    target = Path(scratch) / graph_path.name
    shutil.copy2(graph_path, target)
    return target


def ngram_sentences(walker, raw_walks) -> list[tuple[str, ...]]:
    canonical: set[tuple[str, ...]] = set()
    for raw_walk in raw_walks:
        canonical.add(tuple(walker._take_n_grams(raw_walk)))
        if walker.wildcards is None:
            continue
        for count in walker.wildcards:
            for indices in itertools.combinations(range(1, len(raw_walk)), count):
                transformed = list(raw_walk)
                for index in indices:
                    transformed[index] = Vertex("*")
                canonical.add(tuple(walker._take_n_grams(tuple(transformed))))
    return sorted(canonical)


def sentences_for_entity(walker, variant: Variant, entity: str, raw_walks, walk_seed: int):
    if variant.strategy == "ngram":
        return ngram_sentences(walker, raw_walks)
    sentences = [
        tuple(walker._map_vertex(vertex, position) for position, vertex in enumerate(raw_walk))
        for raw_walk in raw_walks
    ]
    if variant.multi_length_packing != "none":
        hop_counts = [(len(raw_walk) - 1) // 2 for raw_walk in raw_walks]
        payload = f"{walk_seed}\0{entity}\0multi-length-packing".encode("utf-8")
        packing_seed = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")
        sentences = pack_multi_length_sentences(
            sentences,
            hop_counts,
            max_hops=4,
            random_state=packing_seed,
            root_once=variant.multi_length_packing == "root_once",
        )
    return sentences


def output_directory(root: Path, row: dict[str, str]) -> Path:
    return (
        root
        / "corpora"
        / row["dataset"].lower()
        / f"seed_{int(row['master_seed'])}"
        / f"budget_{int(row['budget']):04d}"
        / row["walker"]
    )


def extract(row: dict[str, str], design: dict[str, Any], repository: Path, output_root: Path) -> None:
    target = output_directory(output_root, row)
    completed = target / "COMPLETED.json"
    if completed.is_file():
        print(f"Already complete: {target}")
        return
    partial = target.with_name(target.name + f".partial-{row['task_id']}")
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite incomplete output: {target}")
    if partial.exists():
        failed = partial / "FAILED.json"
        if not failed.is_file():
            raise FileExistsError(f"Refusing to overwrite active or untracked output: {partial}")
        previous = partial.with_name(partial.name + f".failed-{time.time_ns()}")
        partial.rename(previous)
    partial.mkdir(parents=True)

    dataset = row["dataset"]
    seed = int(row["master_seed"])
    budget = int(row["budget"])
    variant = variant_for(design, row["walker"])
    graph_source, entities = dataset_paths(repository, design, dataset)
    graph_path = stage_graph(graph_source)
    graph_hash = sha256_file(graph_source)
    walk_seed = derive_seed(seed, "walk")
    manifest = {
        "status": "running",
        "started_utc": utc_now(),
        "design_id": design["design_id"],
        "task": row,
        "variant": asdict(variant),
        "walk_seed": walk_seed,
        "graph": str(graph_source.relative_to(repository)),
        "graph_sha256": graph_hash,
        "entities": len(entities),
    }
    (partial / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    started = time.perf_counter()
    print(
        f"[start] task={row['task_id']} dataset={dataset} walker={row['walker']} "
        f"seed={seed} budget={budget} roots={len(entities)}",
        flush=True,
    )
    print("[phase] loading graph", flush=True)
    graph = load_graph(graph_path)
    print("[phase] graph loaded", flush=True)
    walker = make_walker(variant, budget, walk_seed)
    walker._entities = set(entities)
    if variant.strategy == "community":
        print("[phase] community detection", flush=True)
        walker._community_detection(graph)
        print("[phase] community detection complete", flush=True)

    counters = {
        "roots": len(entities),
        "requested_walks": len(entities) * budget,
        "realized_walks": 0,
        "complete_walks": 0,
        "early_terminated_walks": 0,
        "unique_walks": 0,
        "sentences": 0,
        "tokens": 0,
        "maximum_directed_context_pairs": 0,
        "restart_tokens": 0,
        "min_sentence_length": None,
        "max_sentence_length": 0,
    }
    corpus_path = partial / "corpus.tsv.gz"
    with gzip.open(corpus_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("root", "walk_index", "tokens"))
        progress_interval = max(1, len(entities) // 100)
        for entity_index, entity in enumerate(entities, start=1):
            raw_walks = walker.extract_walks(graph, Vertex(entity))
            if variant.strategy == "path_count_multi_length":
                valid = len(raw_walks) <= budget
            else:
                valid = len(raw_walks) == budget
            if not valid:
                raise ValueError(f"{variant.name}/{entity}: requested {budget}, got {len(raw_walks)}")
            counters["realized_walks"] += len(raw_walks)
            counters["unique_walks"] += len(set(map(tuple, raw_walks)))
            for raw_walk in raw_walks:
                hops = sum(vertex.predicate for vertex in raw_walk)
                counters["complete_walks" if hops == design["walk"]["depth"] else "early_terminated_walks"] += 1
            sentences = sentences_for_entity(walker, variant, entity, raw_walks, walk_seed)
            if not sentences:
                sentences = [(walker._map_vertex(Vertex(entity), 0),)]
            for sentence_index, sentence in enumerate(sentences):
                writer.writerow((entity, sentence_index, " ".join(sentence)))
                length = len(sentence)
                counters["sentences"] += 1
                counters["tokens"] += length
                counters["maximum_directed_context_pairs"] += maximum_context_pairs(length, design["word2vec"]["window"])
                counters["restart_tokens"] += max(0, sentence.count(entity) - 1)
                current_min = counters["min_sentence_length"]
                counters["min_sentence_length"] = length if current_min is None else min(current_min, length)
                counters["max_sentence_length"] = max(counters["max_sentence_length"], length)
            if entity_index % progress_interval == 0 or entity_index == len(entities):
                elapsed = time.perf_counter() - started
                rate = entity_index / elapsed if elapsed else 0.0
                remaining = (len(entities) - entity_index) / rate if rate else 0.0
                print(
                    f"[progress] roots={entity_index}/{len(entities)} "
                    f"percent={100.0 * entity_index / len(entities):.1f} "
                    f"elapsed_seconds={elapsed:.1f} eta_seconds={remaining:.1f}",
                    flush=True,
                )

    counters["mean_sentence_length"] = counters["tokens"] / counters["sentences"]
    counters["extraction_seconds"] = time.perf_counter() - started
    counters["corpus_sha256"] = sha256_file(corpus_path)
    counters["corpus_bytes"] = corpus_path.stat().st_size
    (partial / "statistics.json").write_text(json.dumps(counters, indent=2) + "\n", encoding="utf-8")
    manifest.update({"status": "complete", "completed_utc": utc_now(), "statistics": counters})
    (partial / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (partial / "COMPLETED.json").write_text(
        json.dumps({"status": "complete", "task_id": row["task_id"], "completed_utc": manifest["completed_utc"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    partial.rename(target)
    print(f"Completed: {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-table", type=Path, required=True)
    parser.add_argument("--array-index", type=int, required=True)
    parser.add_argument("--design", type=Path, default=Path(__file__).resolve().parent / "design.json")
    parser.add_argument("--repository", type=Path, default=REPOSITORY)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    row = read_task(args.task_table, args.array_index)
    design = load_design(args.design)
    variant_for(design, row["walker"])
    if args.dry_run:
        print(json.dumps({"task": row, "target": str(output_directory(args.output_root, row))}, indent=2))
        return
    try:
        extract(row, design, args.repository.resolve(), args.output_root.resolve())
    except BaseException as error:
        target = output_directory(args.output_root.resolve(), row)
        partial = target.with_name(target.name + f".partial-{row['task_id']}")
        if partial.is_dir():
            (partial / "FAILED.json").write_text(
                json.dumps(
                    {
                        "status": "failed",
                        "task_id": row["task_id"],
                        "failed_utc": utc_now(),
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "traceback": traceback.format_exc(),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        raise


if __name__ == "__main__":
    main()
