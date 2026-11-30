"""Run the frozen RDF2Vec design on prepared SW4ML validation datasets.

This runner does not modify ``frozen_design.py``. Master seeds and budgets are
selected at invocation time, while the variant set is deliberately fixed to
RandomWalker plus all three frozen RestartWalker probabilities.

Examples from the repository root::

    # Inspect the initial three-seed plan without writing artifacts.
    .venv/bin/python 1experiments/scripts/run_external_validation.py --dry-run

    # Run one small, resumable technical slice.
    .venv/bin/python 1experiments/scripts/run_external_validation.py \
      --datasets MUTAG --seeds 42 --budgets 4

    # Initial external validation requested for all datasets.
    .venv/bin/python 1experiments/scripts/run_external_validation.py \
      --seeds 42,43,44 --budgets 4,20,100
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_ROOT = Path(__file__).resolve().parent
for package_root in (ROOT / "pyRDF2Vec", ROOT / "dl-evaluation-framework", SCRIPT_ROOT):
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))

from dl_evaluation_framework.evaluation_manager import EvaluationManager  # noqa: E402
from frozen_design import (  # noqa: E402
    MASTER_SEEDS,
    WALK_BUDGETS,
    WORD2VEC,
    derive_seed,
    validate as validate_frozen_design,
)
from run_confirmatory_study import (  # noqa: E402
    VARIANTS as PRIMARY_VARIANTS,
    Variant,
    corpus_statistics,
    environment_manifest,
    extract_corpus,
    load_graph,
    sha256_file,
    train_embeddings,
    utc_now,
    write_corpus_gzip,
    write_json,
    write_statistics,
    write_vectors,
)


DATA_ROOT = ROOT / "data/LOD_ML_Datasets"
OUTPUT_ROOT = ROOT / "1experiments/results/primary/external_validation"
EXTENSION_OUTPUT_ROOT = ROOT / "1experiments/results/ablations/external_validation_extensions"
LOOKAHEAD2_OUTPUT_ROOT = (
    ROOT / "1experiments/results/ablations/external_validation_lookahead2"
)
HARD_DEDUP_OUTPUT_ROOT = (
    ROOT / "1experiments/results/ablations/external_validation_hard_dedup"
)
MULTI_LENGTH_OUTPUT_ROOT = (
    ROOT / "1experiments/results/ablations/external_validation_multi_length"
)
MULTI_LENGTH_DUPLICATES_OUTPUT_ROOT = (
    ROOT
    / "1experiments/results/ablations/external_validation_multi_length_duplicates"
)
PATH_COUNT_MULTI_LENGTH_OUTPUT_ROOT = (
    ROOT
    / "1experiments/results/ablations/external_validation_path_count_multi_length"
)
PATH_COUNT_PACKING_OUTPUT_ROOT = (
    ROOT / "1experiments/results/ablations/external_validation_path_count_packing"
)
PATH_COUNT_ALPHA_OUTPUT_ROOT = (
    ROOT / "1experiments/results/ablations/external_validation_path_count_alpha"
)
RESIDUAL_MASS_PATH_COUNT_OUTPUT_ROOT = (
    ROOT
    / "1experiments/results/ablations/external_validation_residual_mass_path_count"
)
NGRAM_COMMUNITY_OUTPUT_ROOT = (
    ROOT / "1experiments/results/ablations/external_validation_ngram_community"
)
COMMUNITY_PAPER_OUTPUT_ROOT = (
    ROOT / "1experiments/results/ablations/external_validation_community_paper"
)
BUDGET200_COMPARISON_OUTPUT_ROOT = (
    ROOT / "1experiments/results/ablations/external_validation_budget200_comparison"
)
# Ascending practical workload: graph size first, with labelled-root count as
# a secondary consideration for walk extraction.
DATASETS = ("AIFB", "MUTAG", "BGS", "AM")
DEFAULT_SEEDS = MASTER_SEEDS[:3]
# Budget 200 is an explicit external-only extension.  Keep the frozen study
# defaults unchanged while allowing targeted high-budget follow-up runs.
EXTERNAL_WALK_BUDGETS = WALK_BUDGETS + (200,)
RESTART_PROBABILITIES = (0.25, 0.50, 0.75)
COOLDOWN_FLOOR = 0.40


def extension_variants() -> tuple[Variant, ...]:
    """Exploratory, target-independent variants at all frozen probabilities."""
    cooldown = tuple(
        Variant(
            f"cooldown_restart_p{probability:.2f}_floor{COOLDOWN_FLOOR:.2f}",
            probability,
            strategy="cooldown_restart",
            cooldown_floor=COOLDOWN_FLOOR,
            sibling_boost=1.0,
            restart_every_n_hops=1,
        )
        for probability in RESTART_PROBABILITIES
    )
    residual = tuple(
        Variant(
            f"residual_novelty_restart_p{probability:.2f}",
            probability,
            strategy="residual_novelty_restart",
        )
        for probability in RESTART_PROBABILITIES
    )
    context_dedup = tuple(
        Variant(
            f"context_dedup_restart_p{probability:.2f}",
            probability,
            corpus_filter="novelty_window",
            filter_cache_scope="entity",
            filter_context_window=WORD2VEC["window"],
        )
        for probability in RESTART_PROBABILITIES
    )
    return (Variant("random", None),) + cooldown + residual + context_dedup


def lookahead2_variants() -> tuple[Variant, ...]:
    """Context dedup and bounded residual novelty at all frozen probabilities."""
    context_dedup = tuple(
        Variant(
            f"context_dedup_restart_p{probability:.2f}",
            probability,
            corpus_filter="novelty_window",
            filter_cache_scope="entity",
            filter_context_window=WORD2VEC["window"],
        )
        for probability in RESTART_PROBABILITIES
    )
    residual = tuple(
        Variant(
            f"residual_novelty_lookahead2_p{probability:.2f}",
            probability,
            strategy="residual_novelty_restart",
            residual_lookahead=2,
        )
        for probability in RESTART_PROBABILITIES
    )
    return context_dedup + residual


def hard_dedup_variants() -> tuple[Variant, ...]:
    """Entity-level hard edge deduplication without a context-token halo.

    Fully redundant candidate walks emit no sentence and are deliberately not
    replaced.  This keeps the historical no-fill semantics explicit; corpus
    statistics must therefore be used when comparing against normal Restart.
    """
    return tuple(
        Variant(
            f"hard_dedup_restart_p{probability:.2f}",
            probability,
            corpus_filter="novelty_window",
            filter_cache_scope="entity",
            filter_context_window=0,
        )
        for probability in RESTART_PROBABILITIES
    )


def multi_length_variants() -> tuple[Variant, ...]:
    """Unique exact-length random walks with equal quotas over lengths 1--4."""
    return (
        Variant(
            "multi_length_unique",
            None,
            strategy="multi_length_random",
        ),
    )


def multi_length_duplicate_variants() -> tuple[Variant, ...]:
    """Exact-length random walks with equal quotas and repeated walks kept."""
    return (
        Variant(
            "multi_length_duplicates",
            None,
            strategy="multi_length_random",
            multi_length_unique=False,
        ),
    )


def path_count_multi_length_variants() -> tuple[Variant, ...]:
    """Uniform sampling without replacement from remaining complete paths."""
    return (
        Variant(
            "path_count_multi_length",
            None,
            strategy="path_count_multi_length",
        ),
    )


def path_count_packing_variants() -> tuple[Variant, ...]:
    """Sentence-packing ablation plus the unchanged Random baseline."""
    return (
        Variant("random", None),
        Variant(
            "path_count_multi_length_separate",
            None,
            strategy="path_count_multi_length",
        ),
        Variant(
            "path_count_multi_length_packed",
            None,
            strategy="path_count_multi_length",
            multi_length_packing="repeat_root",
        ),
        Variant(
            "path_count_multi_length_packed_root_once",
            None,
            strategy="path_count_multi_length",
            multi_length_packing="root_once",
        ),
    )


def path_count_alpha_variants() -> tuple[Variant, ...]:
    """Length distribution N_k proportional to k**alpha, with packing."""
    return (Variant("random", None),) + tuple(
        Variant(
            f"path_count_alpha{alpha:+.0f}",
            None,
            strategy="path_count_multi_length",
            multi_length_packing="repeat_root",
            path_count_alpha=float(alpha),
        )
        for alpha in (0, 1, 2, -1, -2)
    )


def residual_mass_path_count_variants() -> tuple[Variant, ...]:
    """Root-adaptive length mixture matched to restart discount p=.75."""
    return (
        Variant(
            "residual_mass_path_count_p0.75",
            0.75,
            strategy="residual_mass_path_count",
        ),
    )


def ngram_community_variants() -> tuple[Variant, ...]:
    """Established pyRDF2Vec walkers under the frozen external design."""
    return (
        Variant("ngram_3", None, strategy="ngram"),
        Variant("community_p0.10", None, strategy="community"),
    )


def community_paper_variants() -> tuple[Variant, ...]:
    """Fixed Community baseline exactly as specified in the paper text."""
    return (Variant("community_p0.10_resolution1", None, strategy="community"),)


def budget200_comparison_variants() -> tuple[Variant, ...]:
    """Six central walkers used in the current cross-family comparison."""
    return (
        Variant("random", None),
        Variant("restart_p0.75", 0.75),
        Variant(
            "residual_novelty_lookahead2_p0.75",
            0.75,
            strategy="residual_novelty_restart",
            residual_lookahead=2,
        ),
        Variant(
            "path_count_multi_length",
            None,
            strategy="path_count_multi_length",
        ),
        Variant("ngram_3", None, strategy="ngram"),
        Variant("community_p0.10", None, strategy="community"),
    )


def parse_values(raw: str, allowed: Sequence, converter, label: str):
    values = tuple(converter(value.strip()) for value in raw.split(",") if value.strip())
    invalid = set(values) - set(allowed)
    if not values or invalid or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError(
            f"{label} must be a non-empty unique subset of {list(allowed)}; "
            f"invalid={sorted(invalid)}"
        )
    return values


def labelled_entities(split_directory: Path) -> list[str]:
    entities: list[str] = []
    for filename in ("train.txt", "test.txt"):
        with (split_directory / filename).open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 2:
                    raise ValueError(
                        f"Malformed split row: {split_directory / filename}:{line_number}"
                    )
                entities.append(EvaluationManager.remove_tags(parts[0]))
    if not entities or len(entities) != len(set(entities)):
        raise ValueError(f"Duplicate or empty labelled entities: {split_directory}")
    return entities


def vector_map(entities: Sequence[str], embeddings: np.ndarray):
    return {entity: vector for entity, vector in zip(entities, embeddings)}


def evaluate(
    *,
    dataset: str,
    split_directory: Path,
    master_seed: int,
    budget: int,
    variant: str,
    entities: Sequence[str],
    embeddings: np.ndarray,
) -> list[dict[str, object]]:
    vectors = vector_map(entities, embeddings)
    rows: list[dict[str, object]] = []
    for evaluator in EvaluationManager.DEFAULT_CLASSIFIERS:
        result = evaluator.evaluate(split_directory, vectors)
        if result is None:
            raise RuntimeError(
                f"Classifier {evaluator.classifier_name} failed on {dataset}/{variant}"
            )
        rows.append(
            {
                "dataset": dataset,
                "master_seed": master_seed,
                "budget": budget,
                "variant": variant,
                "classifier": result.classifier_name,
                "accuracy": result.accuracy,
                "gold_standard_size": result.gs_size,
                "missing_vectors": result.number_missed,
                "missing_entities": "|".join(sorted(result.missed)),
            }
        )
    return rows


def write_evaluation(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("Cannot write empty evaluation")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dataset_manifest(dataset: str, prepared: Path) -> dict[str, object]:
    source_manifest = prepared / "manifest.json"
    paths = {
        "graph": prepared / "graph_clean.nt",
        "train": prepared / "train.txt",
        "test": prepared / "test.txt",
        "preparation_manifest": source_manifest,
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return {
        "dataset": dataset,
        "files": {
            name: {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256_file(path),
            }
            for name, path in paths.items()
        },
        "preparation": json.loads(source_manifest.read_text(encoding="utf-8")),
    }


def run_slice(
    *,
    dataset: str,
    master_seed: int,
    budget: int,
    output_directory: Path,
    graph,
    entities: Sequence[str],
    graph_load_seconds: float,
    variants: Sequence[Variant],
) -> None:
    if output_directory.exists():
        if (output_directory / "COMPLETED.json").is_file():
            print(f"Skipping completed slice: {output_directory}", flush=True)
            return
        raise FileExistsError(
            f"Refusing to overwrite incomplete slice: {output_directory}"
        )
    output_directory.mkdir(parents=True)
    corpora = output_directory / "corpora"
    vectors = output_directory / "vectors"
    corpora.mkdir()
    vectors.mkdir()

    prepared = DATA_ROOT / dataset / "prepared"
    walk_seed = derive_seed(master_seed, "walk")
    word2vec_seed = derive_seed(master_seed, "word2vec")
    manifest = {
        "status": "running",
        "started_utc": utc_now(),
        "dataset": dataset,
        "master_seed": master_seed,
        "walk_seed": walk_seed,
        "word2vec_seed": word2vec_seed,
        "budget": budget,
        "variants": [asdict(variant) for variant in variants],
        "word2vec": {**WORD2VEC, "seed": word2vec_seed},
        "environment": environment_manifest(),
        "data": dataset_manifest(dataset, prepared),
    }
    write_json(output_directory / "manifest.json", manifest)

    try:
        statistics = []
        evaluation_rows: list[dict[str, object]] = []
        for variant in variants:
            print(
                f"[{dataset}] {variant.name}: extracting {budget} walks/root",
                flush=True,
            )
            corpus, raw_walks, extraction_seconds = extract_corpus(
                graph, entities, variant, budget, walk_seed
            )
            corpus_path = corpora / f"{variant.name}.tsv.gz"
            write_corpus_gzip(corpus_path, entities, corpus)
            print(f"[{dataset}] {variant.name}: training Word2Vec", flush=True)
            embeddings, training_seconds = train_embeddings(
                corpus, entities, word2vec_seed
            )
            vector_path = vectors / f"{variant.name}.txt"
            write_vectors(vector_path, entities, embeddings)
            statistics.append(
                corpus_statistics(
                    tc=dataset,
                    variant=variant,
                    master_seed=master_seed,
                    walk_seed=walk_seed,
                    budget=budget,
                    entities=entities,
                    corpus=corpus,
                    raw_walks=raw_walks,
                    extraction_seconds=extraction_seconds,
                    training_seconds=training_seconds,
                    corpus_path=corpus_path,
                    vector_path=vector_path,
                )
            )
            evaluation_rows.extend(
                evaluate(
                    dataset=dataset,
                    split_directory=prepared,
                    master_seed=master_seed,
                    budget=budget,
                    variant=variant.name,
                    entities=entities,
                    embeddings=embeddings,
                )
            )

        statistics_path = output_directory / "corpus_statistics.csv"
        evaluation_path = output_directory / "individual_results.csv"
        write_statistics(statistics_path, statistics)
        write_evaluation(evaluation_path, evaluation_rows)
        expected_rows = len(variants) * len(EvaluationManager.DEFAULT_CLASSIFIERS)
        if len(evaluation_rows) != expected_rows:
            raise RuntimeError(
                f"Expected {expected_rows} evaluation rows, got {len(evaluation_rows)}"
            )
        if any(row["missing_vectors"] for row in evaluation_rows):
            raise RuntimeError("Evaluation unexpectedly missed labelled vectors")
        manifest.update(
            {
                "status": "complete",
                "completed_utc": utc_now(),
                "graph_load_seconds": graph_load_seconds,
                "labelled_roots": len(entities),
                "evaluation_rows": len(evaluation_rows),
                "statistics_sha256": sha256_file(statistics_path),
                "evaluation_sha256": sha256_file(evaluation_path),
            }
        )
        write_json(output_directory / "manifest.json", manifest)
        write_json(
            output_directory / "COMPLETED.json",
            {"completed_utc": manifest["completed_utc"], "status": "complete"},
        )
        print(f"Completed: {output_directory}", flush=True)
    except BaseException as error:
        manifest.update(
            {
                "status": "failed",
                "failed_utc": utc_now(),
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
        )
        write_json(output_directory / "manifest.json", manifest)
        raise


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", default=",".join(DATASETS), help="Comma-separated dataset subset"
    )
    parser.add_argument(
        "--seeds",
        default=",".join(map(str, DEFAULT_SEEDS)),
        help="Comma-separated frozen master-seed subset (default: 42,43,44)",
    )
    parser.add_argument(
        "--budgets",
        default=",".join(map(str, WALK_BUDGETS)),
        help=(
            "Comma-separated external budget subset; defaults to the frozen "
            "4,20,100 design and additionally permits the follow-up budget 200"
        ),
    )
    parser.add_argument(
        "--variant-set",
        choices=(
            "primary",
            "extensions",
            "lookahead2",
            "hard_dedup",
            "multi_length",
            "multi_length_duplicates",
            "path_count_multi_length",
            "path_count_packing",
            "path_count_alpha",
            "residual_mass_path_count",
            "ngram_community",
            "community_paper",
            "budget200_comparison",
        ),
        default="primary",
        help=(
            "primary: Random + normal Restart; extensions: Random + Flooring "
            "+ full Residual Novelty + Context Dedup; lookahead2: Context "
            "Dedup + Residual Novelty with lookahead 2; hard_dedup: entity-"
            "level edge deduplication without a context halo or walk refill; "
            "multi_length: unique exact-length random walks with equal quotas; "
            "multi_length_duplicates: same length mixture with repeats kept"
            "; path_count_multi_length: sample remaining complete paths "
            "proportionally to their suffix counts"
            "; path_count_packing: Random plus separate and packed Path "
            "Count corpora, with repeated-root and root-once packing"
            "; path_count_alpha: Random plus packed Path Count with "
            "N_k proportional to k^alpha for alpha 0, 1, 2, -1, -2"
            "; residual_mass_path_count: adaptive lengths with restart "
            "discount p=.75"
            "; ngram_community: NGram(3) and Community(hop=.10)"
            "; community_paper: fixed Community(hop=.10, resolution=1) only"
            "; budget200_comparison: six central walkers for the high-budget "
            "follow-up"
        ),
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    validate_frozen_design()
    arguments = make_parser().parse_args()
    datasets = parse_values(arguments.datasets, DATASETS, str.upper, "datasets")
    seeds = parse_values(arguments.seeds, MASTER_SEEDS, int, "seeds")
    budgets = parse_values(
        arguments.budgets, EXTERNAL_WALK_BUDGETS, int, "budgets"
    )
    variants_by_set = {
        "primary": PRIMARY_VARIANTS,
        "extensions": extension_variants(),
        "lookahead2": lookahead2_variants(),
        "hard_dedup": hard_dedup_variants(),
        "multi_length": multi_length_variants(),
        "multi_length_duplicates": multi_length_duplicate_variants(),
        "path_count_multi_length": path_count_multi_length_variants(),
        "path_count_packing": path_count_packing_variants(),
        "path_count_alpha": path_count_alpha_variants(),
        "residual_mass_path_count": residual_mass_path_count_variants(),
        "ngram_community": ngram_community_variants(),
        "community_paper": community_paper_variants(),
        "budget200_comparison": budget200_comparison_variants(),
    }
    output_by_set = {
        "primary": OUTPUT_ROOT,
        "extensions": EXTENSION_OUTPUT_ROOT,
        "lookahead2": LOOKAHEAD2_OUTPUT_ROOT,
        "hard_dedup": HARD_DEDUP_OUTPUT_ROOT,
        "multi_length": MULTI_LENGTH_OUTPUT_ROOT,
        "multi_length_duplicates": MULTI_LENGTH_DUPLICATES_OUTPUT_ROOT,
        "path_count_multi_length": PATH_COUNT_MULTI_LENGTH_OUTPUT_ROOT,
        "path_count_packing": PATH_COUNT_PACKING_OUTPUT_ROOT,
        "path_count_alpha": PATH_COUNT_ALPHA_OUTPUT_ROOT,
        "residual_mass_path_count": RESIDUAL_MASS_PATH_COUNT_OUTPUT_ROOT,
        "ngram_community": NGRAM_COMMUNITY_OUTPUT_ROOT,
        "community_paper": COMMUNITY_PAPER_OUTPUT_ROOT,
        "budget200_comparison": BUDGET200_COMPARISON_OUTPUT_ROOT,
    }
    variants = variants_by_set[arguments.variant_set]
    default_output = output_by_set[arguments.variant_set]
    output_root = (arguments.output_root or default_output).resolve()
    plan = {
        "datasets": list(datasets),
        "master_seeds": list(seeds),
        "budgets": list(budgets),
        "variant_set": arguments.variant_set,
        "status": f"external_validation_{arguments.variant_set}",
        "variants": [variant.name for variant in variants],
        "slices": len(datasets) * len(seeds) * len(budgets),
        "embedding_trainings": len(datasets)
        * len(seeds)
        * len(budgets)
        * len(variants),
        "output_root": str(output_root),
    }
    print(json.dumps(plan, indent=2), flush=True)
    if arguments.dry_run:
        print("Dry run only: no files written and no models trained.")
        return
    for dataset in datasets:
        prepared = DATA_ROOT / dataset / "prepared"
        pending = [
            (seed, budget)
            for seed in seeds
            for budget in budgets
            if not (
                output_root
                / dataset.lower()
                / f"seed_{seed}"
                / f"budget_{budget:03d}"
                / "COMPLETED.json"
            ).is_file()
        ]
        if not pending:
            print(f"[{dataset}] All requested slices already complete", flush=True)
            continue
        print(f"[{dataset}] Loading graph once for {len(pending)} slices", flush=True)
        graph_load_start = time.perf_counter()
        graph = load_graph(prepared / "graph_clean.nt")
        graph_load_seconds = time.perf_counter() - graph_load_start
        entities = labelled_entities(prepared)
        for seed in seeds:
            for budget in budgets:
                run_slice(
                    dataset=dataset,
                    master_seed=seed,
                    budget=budget,
                    output_directory=(
                        output_root
                        / dataset.lower()
                        / f"seed_{seed}"
                        / f"budget_{budget:03d}"
                    ),
                    graph=graph,
                    entities=entities,
                    graph_load_seconds=graph_load_seconds,
                    variants=variants,
                )


if __name__ == "__main__":
    main()
