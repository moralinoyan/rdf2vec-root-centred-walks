"""Gate-2 pilot and batch orchestrator for the frozen confirmatory study.

The pilot uses exactly the production code path, but restricts execution to
TC09, master seed 42, budget 4, and the four frozen walker variants.  It writes
all artifacts needed to audit a later full run.  It does not aggregate or print
accuracy results for scientific interpretation.

Examples from the repository root::

    # Inspect the immutable pilot plan without training.
    .venv/bin/python 1experiments/scripts/run_confirmatory_study.py --pilot --dry-run

    # Execute the technical pilot.
    .venv/bin/python 1experiments/scripts/run_confirmatory_study.py --pilot

    # Execute one resumable full-study slice after the pilot is accepted.
    .venv/bin/python 1experiments/scripts/run_confirmatory_study.py \
      --full-study \
      --test-cases tc01,tc02 --budgets 4 --seeds 42
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import itertools
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_root in (ROOT / "pyRDF2Vec", ROOT / "dl-evaluation-framework"):
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from dl_evaluation_framework.evaluation_manager import (  # noqa: E402
    EvaluationManager,
    VectorTuple,
)
from frozen_design import (  # noqa: E402
    DEDUPLICATE,
    MASTER_SEEDS,
    MAX_DEPTH,
    OUTPUT_DIRECTORY,
    RESTART_EVERY_N_HOPS,
    RESTART_PROBABILITIES,
    SEPARATE_RESTARTS,
    TEST_CASES,
    WALK_BUDGETS,
    WITH_VISITED,
    WORD2VEC,
    derive_seed,
    validate as validate_frozen_design,
)
from pyrdf2vec.embedders import Word2Vec  # noqa: E402
from pyrdf2vec.graphs import KG, Vertex  # noqa: E402
from pyrdf2vec.walkers import (  # noqa: E402
    CommunityWalker,
    CooldownRestartWalker,
    MultiLengthRandomWalker,
    NGramWalker,
    NoveltyRestartWalker,
    RandomWalker,
    PathCountMultiLengthWalker,
    ResidualNoveltyRestartWalker,
    ResidualMassPathCountWalker,
    RestartWalker,
)


DATA_ROOT = ROOT / "DL-TC-Generator/results/v1/synthetic_ontology"
Sentence = Tuple[str, ...]
Corpus = List[List[Sentence]]
RawWalk = Tuple[Vertex, ...]


@dataclass(frozen=True)
class Variant:
    name: str
    restart_probability: Optional[float]
    strategy: str = "restart"
    saturated_restart_probability: Optional[float] = None
    cooldown_floor: Optional[float] = None
    sibling_boost: float = 1.0
    restart_every_n_hops: Optional[int] = None
    corpus_filter: Optional[str] = None
    filter_cache_scope: str = "entity"
    filter_context_window: Optional[int] = None
    residual_lookahead: Optional[int] = None
    multi_length_unique: bool = True
    # Path-Count alpha exclusively controls the walk-length distribution:
    # N_k = N * k**alpha / sum(i**alpha). Branch selection always uses the
    # untempered suffix-path counts with no separate exponent.
    path_count_alpha: float = 0.0
    multi_length_packing: str = "none"
    ngram_grams: int = 3
    ngram_wildcards: Optional[int] = None


@dataclass(frozen=True)
class CorpusStatistics:
    test_case: str
    variant: str
    master_seed: int
    walk_seed: int
    budget: int
    roots: int
    requested_walks: int
    realized_walks: int
    complete_walks: int
    early_terminated_walks: int
    unique_walks: int
    sentences: int
    tokens: int
    mean_sentence_length: float
    min_sentence_length: int
    max_sentence_length: int
    maximum_directed_context_pairs: int
    restart_tokens: int
    extraction_seconds: float
    training_seconds: float
    corpus_path: str
    corpus_sha256: str
    vector_path: str
    vector_sha256: str


VARIANTS = (Variant("random", None),) + tuple(
    Variant(f"restart_p{probability:.2f}", probability)
    for probability in RESTART_PROBABILITIES
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_path(path: Path) -> str:
    """Prefer repository-relative paths, while supporting external outputs."""
    absolute = path.resolve()
    try:
        return str(absolute.relative_to(ROOT))
    except ValueError:
        return str(absolute)


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed-as-package"


def git_state() -> Dict[str, object]:
    def run(*arguments: str) -> str:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    try:
        status = run("status", "--short")
        return {
            "commit": run("rev-parse", "HEAD"),
            "dirty": bool(status),
            "status": status.splitlines(),
        }
    except (OSError, subprocess.CalledProcessError) as error:
        return {"error": str(error)}


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_entities(path: Path) -> List[str]:
    entities: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entities.append(EvaluationManager.remove_tags(line.split("\t", 1)[1]))
    if not entities or len(entities) != len(set(entities)):
        raise ValueError(f"Invalid entity dictionary: {path}")
    return entities


def load_graph(path: Path) -> KG:
    graph = KG()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip().rstrip(" .")
            if not line:
                continue
            parts = line.split(" ", 2)
            if len(parts) != 3:
                raise ValueError(f"Malformed triple at {path}:{line_number}")
            subject, predicate, obj = (token.strip("<>") for token in parts)
            subject_vertex = Vertex(subject)
            object_vertex = Vertex(obj)
            predicate_vertex = Vertex(
                predicate,
                predicate=True,
                vprev=subject_vertex,
                vnext=object_vertex,
            )
            graph.add_walk(subject_vertex, predicate_vertex, object_vertex)
    return graph


def restart_interval_hops(variant: Variant) -> int:
    if variant.restart_every_n_hops is not None:
        return variant.restart_every_n_hops
    return RESTART_EVERY_N_HOPS


def make_walker(variant: Variant, budget: int, walk_seed: int):
    common = {
        "random_state": walk_seed,
        "n_jobs": 1,
        "md5_bytes": None,
        "with_visited": WITH_VISITED,
        "deduplicate": DEDUPLICATE,
    }
    if variant.strategy == "multi_length_random":
        return MultiLengthRandomWalker(
            MAX_DEPTH,
            budget,
            unique_walks=variant.multi_length_unique,
            **common,
        )
    if variant.strategy == "ngram":
        wildcards = (
            None
            if variant.ngram_wildcards is None
            else [variant.ngram_wildcards]
        )
        return NGramWalker(
            MAX_DEPTH,
            budget,
            grams=variant.ngram_grams,
            wildcards=wildcards,
            **common,
        )
    if variant.strategy == "community":
        return CommunityWalker(
            MAX_DEPTH,
            budget,
            random_state=walk_seed,
            n_jobs=1,
            md5_bytes=None,
            with_reverse=False,
            hop_prob=0.1,
            resolution=1,
        )
    if variant.strategy == "path_count_multi_length":
        return PathCountMultiLengthWalker(
            MAX_DEPTH,
            budget,
            alpha=variant.path_count_alpha,
            **common,
        )
    if variant.strategy == "residual_mass_path_count":
        if variant.restart_probability is None:
            raise ValueError(
                "residual_mass_path_count requires restart_probability"
            )
        return ResidualMassPathCountWalker(
            MAX_DEPTH,
            budget,
            restart_probability=variant.restart_probability,
            **common,
        )
    if variant.restart_probability is None:
        return RandomWalker(MAX_DEPTH, budget, **common)
    restart_n = restart_interval_hops(variant)
    if variant.strategy == "novelty_restart":
        return NoveltyRestartWalker(
            MAX_DEPTH,
            budget,
            n=restart_n,
            restart_prob=variant.restart_probability,
            saturated_restart_prob=float(
                variant.saturated_restart_probability or 0.0
            ),
            **common,
        )
    if variant.strategy == "cooldown_restart":
        if variant.cooldown_floor is None:
            raise ValueError("cooldown_restart requires cooldown_floor")
        return CooldownRestartWalker(
            MAX_DEPTH,
            budget,
            n=restart_n,
            restart_prob=variant.restart_probability,
            cooldown_floor=variant.cooldown_floor,
            sibling_boost=variant.sibling_boost,
            **common,
        )
    if variant.strategy == "residual_novelty_restart":
        return ResidualNoveltyRestartWalker(
            MAX_DEPTH,
            budget,
            n=restart_n,
            restart_prob=variant.restart_probability,
            lookahead=variant.residual_lookahead,
            **common,
        )
    if variant.strategy != "restart":
        raise ValueError(f"Unknown walker strategy: {variant.strategy}")
    return RestartWalker(
        MAX_DEPTH,
        budget,
        n=restart_n,
        restart_prob=variant.restart_probability,
        **common,
    )


def extract_corpus(
    graph: KG,
    entities: Sequence[str],
    variant: Variant,
    budget: int,
    walk_seed: int,
) -> Tuple[Corpus, List[RawWalk], float]:
    if SEPARATE_RESTARTS:
        raise AssertionError("Frozen primary design requires unseparated corpora")
    corpus: Corpus = []
    raw_walks_flat: List[RawWalk] = []
    start = time.perf_counter()
    walker = make_walker(variant, budget, walk_seed)
    walker._entities = set(entities)
    if variant.strategy == "community":
        walker._community_detection(graph)
    for entity in entities:
        emitted_edges: set[Tuple[str, str, str]] = set()
        raw_walks = walker.extract_walks(graph, Vertex(entity))
        if variant.strategy in {
            "multi_length_random",
            "path_count_multi_length",
            "residual_mass_path_count",
        }:
            valid_count = len(raw_walks) <= budget
        else:
            valid_count = len(raw_walks) == budget
        if not valid_count:
            raise ValueError(
                f"{variant.name}/{entity}: requested {budget}, got {len(raw_walks)}"
            )
        entity_sentences: List[Sentence] = []
        if variant.strategy == "ngram":
            canonical: set[Sentence] = set()
            for raw_walk in raw_walks:
                raw_walks_flat.append(tuple(raw_walk))
                canonical.add(tuple(walker._take_n_grams(raw_walk)))
                if walker.wildcards is None:
                    continue
                for wildcard_count in walker.wildcards:
                    for indices in itertools.combinations(
                        range(1, len(raw_walk)), wildcard_count
                    ):
                        transformed = list(raw_walk)
                        for index in indices:
                            transformed[index] = Vertex("*")
                        canonical.add(
                            tuple(walker._take_n_grams(tuple(transformed)))
                        )
            entity_sentences.extend(sorted(canonical))
            corpus.append(entity_sentences)
            continue
        for raw_walk in raw_walks:
            raw_walks_flat.append(tuple(raw_walk))
            if variant.corpus_filter is None:
                entity_sentences.append(
                    tuple(
                        walker._map_vertex(vertex, position)
                        for position, vertex in enumerate(raw_walk)
                    )
                )
                continue
            if variant.corpus_filter != "novelty_window":
                raise ValueError(
                    f"Unknown corpus filter: {variant.corpus_filter}"
                )
            if variant.filter_cache_scope not in {"entity", "walk"}:
                raise ValueError(
                    "filter_cache_scope must be 'entity' or 'walk'"
                )
            if variant.filter_cache_scope == "walk":
                emitted_edges = set()
            context_window = (
                WORD2VEC["window"]
                if variant.filter_context_window is None
                else variant.filter_context_window
            )
            if context_window < 0:
                raise ValueError("filter_context_window must be >= 0")
            entity_sentences.extend(
                novelty_window_sentences(
                    tuple(raw_walk),
                    walker,
                    emitted_edges,
                    context_window,
                )
            )
        if variant.multi_length_packing != "none":
            if variant.multi_length_packing not in {"repeat_root", "root_once"}:
                raise ValueError(
                    "multi_length_packing must be 'none', 'repeat_root', "
                    "or 'root_once'"
                )
            if variant.strategy != "path_count_multi_length":
                raise ValueError(
                    "multi_length_packing is only supported for "
                    "path_count_multi_length"
                )
            if variant.corpus_filter is not None:
                raise ValueError(
                    "multi_length_packing cannot be combined with a corpus filter"
                )
            hop_counts = [(len(raw_walk) - 1) // 2 for raw_walk in raw_walks]
            entity_sentences = pack_multi_length_sentences(
                entity_sentences,
                hop_counts,
                max_hops=MAX_DEPTH,
                random_state=_packing_seed(walk_seed, entity),
                root_once=variant.multi_length_packing == "root_once",
            )
        # Keep every requested entity in the Word2Vec vocabulary, including
        # graph leaves whose candidate walks contain no traversed edge.
        if not entity_sentences:
            entity_sentences.append((walker._map_vertex(Vertex(entity), 0),))
        corpus.append(entity_sentences)
    return corpus, raw_walks_flat, time.perf_counter() - start


def _packing_seed(walk_seed: int, entity: str) -> int:
    """Derive a stable entity-local seed without changing walker sampling."""
    payload = f"{walk_seed}\0{entity}\0multi-length-packing".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def _can_sum_to(values: Sequence[int], target: int) -> bool:
    """Return whether a subset of ``values`` exactly fills ``target``."""
    reachable = {0}
    for value in values:
        reachable |= {
            subtotal + value
            for subtotal in tuple(reachable)
            if subtotal + value <= target
        }
        if target in reachable:
            return True
    return target in reachable


def pack_multi_length_sentences(
    sentences: Sequence[Sentence],
    hop_counts: Sequence[int],
    *,
    max_hops: int,
    random_state: int,
    root_once: bool,
) -> List[Sentence]:
    """Randomly pack complete walks into sentences with a fixed hop budget.

    Every input walk is used exactly once and is never truncated.  Candidates
    that permit an exact completion of the current ``max_hops`` bin are
    preferred.  If the remaining multiset cannot fill a bin exactly (for
    example in a sparse root), the bin is emitted underfull rather than
    exceeding the budget or dropping a walk.

    With ``root_once=False`` all walk tokens are concatenated, including the
    root at every restart.  With ``root_once=True`` the first token of every
    later walk in the same sentence is omitted.
    """
    if len(sentences) != len(hop_counts):
        raise ValueError("sentences and hop_counts must have equal length")
    if max_hops < 1:
        raise ValueError("max_hops must be >= 1")
    if any(hops < 1 or hops > max_hops for hops in hop_counts):
        raise ValueError("each walk must have between 1 and max_hops hops")
    if not sentences:
        return []

    rng = np.random.RandomState(random_state)
    pending = list(range(len(sentences)))
    packed: List[Sentence] = []
    while pending:
        remaining = max_hops
        selected: List[int] = []
        while True:
            fitting = [index for index in pending if hop_counts[index] <= remaining]
            if not fitting:
                break
            completable = []
            for index in fitting:
                remainder = remaining - hop_counts[index]
                other_hops = [
                    hop_counts[other]
                    for other in pending
                    if other != index
                ]
                if remainder == 0 or _can_sum_to(other_hops, remainder):
                    completable.append(index)
            candidates = completable or fitting
            chosen = candidates[int(rng.randint(len(candidates)))]
            selected.append(chosen)
            pending.remove(chosen)
            remaining -= hop_counts[chosen]
            if remaining == 0:
                break

        tokens: List[str] = []
        for position, index in enumerate(selected):
            sentence = sentences[index]
            tokens.extend(sentence[1:] if root_once and position else sentence)
        packed.append(tuple(tokens))
    return packed


def novelty_window_sentences(
    raw_walk: RawWalk,
    walker,
    emitted_edges: set[Tuple[str, str, str]],
    context_window: int,
) -> List[Sentence]:
    """Emit only novel-edge regions plus their real Word2Vec context.

    The input walk is never spliced: every emitted sentence is a contiguous
    slice of the original token sequence.  Previously emitted edges may occur
    again only inside the context halo of a newly observed edge.
    """
    edge_spans: List[Tuple[int, int, Tuple[str, str, str]]] = []
    for predicate_index, vertex in enumerate(raw_walk):
        if not vertex.predicate:
            continue
        if predicate_index == 0 or predicate_index + 1 >= len(raw_walk):
            raise ValueError("Malformed walk: predicate lacks subject or object")
        subject = raw_walk[predicate_index - 1]
        obj = raw_walk[predicate_index + 1]
        if subject.predicate or obj.predicate:
            raise ValueError("Malformed walk: adjacent predicate vertices")
        edge_spans.append(
            (
                predicate_index - 1,
                predicate_index + 2,
                (subject.name, vertex.name, obj.name),
            )
        )

    locally_novel: set[Tuple[str, str, str]] = set()
    intervals: List[Tuple[int, int]] = []
    for start, end, edge_key in edge_spans:
        if edge_key in emitted_edges or edge_key in locally_novel:
            continue
        locally_novel.add(edge_key)
        interval_start = max(0, start - context_window)
        interval_end = min(len(raw_walk), end + context_window)
        # Do not leave a dangling predicate at either sentence boundary.
        if raw_walk[interval_start].predicate:
            interval_start -= 1
        if raw_walk[interval_end - 1].predicate:
            interval_end = min(len(raw_walk), interval_end + 1)
        intervals.append((interval_start, interval_end))

    if not intervals:
        return []

    merged: List[Tuple[int, int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    for edge_start, edge_end, edge_key in edge_spans:
        if any(
            interval_start <= edge_start and edge_end <= interval_end
            for interval_start, interval_end in merged
        ):
            emitted_edges.add(edge_key)

    return [
        tuple(
            walker._map_vertex(vertex, position)
            for position, vertex in enumerate(
                raw_walk[interval_start:interval_end],
                start=interval_start,
            )
        )
        for interval_start, interval_end in merged
    ]


def write_corpus_gzip(
    path: Path, entities: Sequence[str], corpus: Corpus
) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("root", "walk_index", "tokens"))
        for root, sentences in zip(entities, corpus):
            for walk_index, sentence in enumerate(sentences):
                writer.writerow((root, walk_index, " ".join(sentence)))


def maximum_context_pairs(length: int, window: int) -> int:
    return sum(
        min(window, position) + min(window, length - position - 1)
        for position in range(length)
    )


def train_embeddings(
    corpus: Corpus,
    entities: Sequence[str],
    word2vec_seed: int,
    epochs: Optional[int] = None,
    workers: Optional[int] = None,
    vector_size: Optional[int] = None,
) -> Tuple[np.ndarray, float]:
    parameters = dict(WORD2VEC)
    parameters["seed"] = word2vec_seed
    if epochs is not None:
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        parameters["epochs"] = epochs
    if workers is not None:
        if workers <= 0:
            raise ValueError("workers must be positive")
        parameters["workers"] = workers
    if vector_size is not None:
        if vector_size <= 0:
            raise ValueError("vector_size must be positive")
        parameters["vector_size"] = vector_size
    embedder = Word2Vec(**parameters)
    start = time.perf_counter()
    embedder.fit(corpus)
    duration = time.perf_counter() - start
    embeddings = np.asarray(embedder.transform(list(entities)), dtype=np.float64)
    expected_size = int(parameters["vector_size"])
    if embeddings.shape != (len(entities), expected_size):
        raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Word2Vec produced non-finite embeddings")
    return embeddings, duration


def write_vectors(
    path: Path, entities: Sequence[str], embeddings: np.ndarray
) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for entity, vector in zip(entities, embeddings):
            values = " ".join(format(float(value), ".17g") for value in vector)
            handle.write(f"{entity} {values}\n")


def corpus_statistics(
    *,
    tc: str,
    variant: Variant,
    master_seed: int,
    walk_seed: int,
    budget: int,
    entities: Sequence[str],
    corpus: Corpus,
    raw_walks: Sequence[RawWalk],
    extraction_seconds: float,
    training_seconds: float,
    corpus_path: Path,
    vector_path: Path,
) -> CorpusStatistics:
    sentences = [sentence for entity_corpus in corpus for sentence in entity_corpus]
    lengths = [len(sentence) for sentence in sentences]
    graph_hops = [sum(vertex.predicate for vertex in walk) for walk in raw_walks]
    unique_walks = len(set(raw_walks))
    restart_tokens = sum(
        max(0, sentence.count(root) - 1)
        for root, entity_corpus in zip(entities, corpus)
        for sentence in entity_corpus
    )
    return CorpusStatistics(
        test_case=tc,
        variant=variant.name,
        master_seed=master_seed,
        walk_seed=walk_seed,
        budget=budget,
        roots=len(entities),
        requested_walks=len(entities) * budget,
        realized_walks=len(raw_walks),
        complete_walks=sum(hops == MAX_DEPTH for hops in graph_hops),
        early_terminated_walks=sum(hops < MAX_DEPTH for hops in graph_hops),
        unique_walks=unique_walks,
        sentences=len(sentences),
        tokens=sum(lengths),
        mean_sentence_length=mean(lengths),
        min_sentence_length=min(lengths),
        max_sentence_length=max(lengths),
        maximum_directed_context_pairs=sum(
            maximum_context_pairs(length, WORD2VEC["window"])
            for length in lengths
        ),
        restart_tokens=restart_tokens,
        extraction_seconds=extraction_seconds,
        training_seconds=training_seconds,
        corpus_path=manifest_path(corpus_path),
        corpus_sha256=sha256_file(corpus_path),
        vector_path=manifest_path(vector_path),
        vector_sha256=sha256_file(vector_path),
    )


def write_statistics(path: Path, rows: Sequence[CorpusStatistics]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def merge_vectors(sources: Iterable[Path], destination: Path) -> None:
    seen = set()
    with destination.open("w", encoding="utf-8", newline="\n") as output:
        for source in sources:
            with source.open("r", encoding="utf-8") as input_file:
                for line in input_file:
                    entity = line.split(" ", 1)[0]
                    if entity in seen:
                        raise ValueError(f"Duplicate merged vector: {entity}")
                    seen.add(entity)
                    output.write(line)


def labelled_entities(split_dir: Path) -> set:
    result = set()
    for filename in ("train.txt", "test.txt"):
        with (split_dir / filename).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    result.add(EvaluationManager.remove_tags(line.split()[0]))
    return result


def vector_entities(path: Path) -> set:
    with path.open("r", encoding="utf-8") as handle:
        return {line.split(" ", 1)[0] for line in handle if line.strip()}


def validate_evaluation_coverage(
    test_cases: Sequence[str], vectors: Sequence[VectorTuple]
) -> Dict[str, Dict[str, object]]:
    """Report dataset-induced gaps and require identical coverage by variant."""
    report: Dict[str, Dict[str, object]] = {}
    missing_by_tc: Dict[str, set] = {}
    for vector in vectors:
        available = vector_entities(Path(vector.vector_path))
        for tc in test_cases:
            split_dir = (
                DATA_ROOT / tc / "synthetic_ontology/1000/train_test"
            )
            required = labelled_entities(split_dir)
            missing = required - available
            if tc in missing_by_tc and missing != missing_by_tc[tc]:
                raise ValueError(
                    f"Coverage differs by variant for {tc}: "
                    f"{vector.vector_name} has {len(missing)} missing vectors, "
                    f"expected {len(missing_by_tc[tc])}"
                )
            missing_by_tc.setdefault(tc, missing)
            report[f"{vector.vector_name}/{tc}"] = {
                "required": len(required),
                "available": len(required - missing),
                "missing": len(missing),
                "missing_entities": sorted(missing),
            }
    return report


def validate_evaluation_outputs(
    evaluation_dir: Path,
    variants: Sequence[Variant],
    coverage: Dict[str, Dict[str, object]],
) -> Dict[str, object]:
    """Check technical completeness without inspecting accuracy values."""
    individual_path = evaluation_dir / "individual_results.csv"
    missing_path = evaluation_dir / "missing_urls.csv"
    if not individual_path.is_file() or not missing_path.is_file():
        raise RuntimeError("Evaluation framework outputs are incomplete")

    with individual_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError("Evaluation framework produced no result rows")
    expected_variants = {variant.name for variant in variants}
    observed_variants = {row["Vector Name"] for row in rows}
    if observed_variants != expected_variants:
        raise RuntimeError(
            "Evaluation output variant mismatch: "
            f"expected {sorted(expected_variants)}, "
            f"observed {sorted(observed_variants)}"
        )

    with missing_path.open("r", encoding="utf-8", newline="") as handle:
        missing_rows = list(csv.DictReader(handle))
    expected_missing = {
        variant.name: set().union(
            *(
                set(details["missing_entities"])
                for key, details in coverage.items()
                if key.startswith(f"{variant.name}/")
            )
        )
        for variant in variants
    }
    observed_missing = {variant.name: set() for variant in variants}
    for row in missing_rows:
        observed_missing.setdefault(row["Vector Name"], set()).add(
            row["Missing URL"]
        )
    if observed_missing != expected_missing:
        raise RuntimeError(
            "Framework missing-vector report differs from the pre-evaluation "
            "coverage audit"
        )

    output_files = sorted(
        path for path in evaluation_dir.iterdir() if path.is_file()
    )
    return {
        "result_rows": len(rows),
        "variants": sorted(observed_variants),
        "missing_vectors_by_variant": {
            name: len(entities) for name, entities in observed_missing.items()
        },
        "files": {
            path.name: sha256_file(path) for path in output_files
        },
    }


def environment_manifest() -> Dict[str, object]:
    return {
        "created_utc": utc_now(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "versions": {
            name: package_version(name)
            for name in ("numpy", "gensim", "scikit-learn", "rdflib")
        },
        "git": git_state(),
    }


def dataset_manifest(test_cases: Sequence[str]) -> Dict[str, object]:
    result: Dict[str, object] = {}
    for tc in test_cases:
        tc_root = DATA_ROOT / tc / "synthetic_ontology"
        files = {
            name: tc_root / relative
            for name, relative in {
                "graph": "graph.nt",
                "entities": "dgl-ke-graph/data/entities.dict",
                "train": "1000/train_test/train.txt",
                "test": "1000/train_test/test.txt",
            }.items()
        }
        for path in files.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        result[tc] = {
            name: {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256_file(path),
            }
            for name, path in files.items()
        }
    return result


def run_slice(
    *,
    test_cases: Sequence[str],
    master_seed: int,
    budget: int,
    output_dir: Path,
    pilot: bool,
    variants: Sequence[Variant] = VARIANTS,
    word2vec_epochs: Optional[int] = None,
    word2vec_workers: Optional[int] = None,
) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    output_dir.mkdir(parents=True)
    corpora_dir = output_dir / "corpora"
    per_tc_vectors = output_dir / "vectors/per_test_case"
    corpora_dir.mkdir(parents=True)
    per_tc_vectors.mkdir(parents=True)

    walk_seed = derive_seed(master_seed, "walk")
    word2vec_seed = derive_seed(master_seed, "word2vec")
    manifest = {
        "status": "running",
        "pilot": pilot,
        "started_utc": utc_now(),
        "test_cases": list(test_cases),
        "master_seed": master_seed,
        "walk_seed": walk_seed,
        "word2vec_seed": word2vec_seed,
        "budget": budget,
        "variants": [asdict(variant) for variant in variants],
        "walker": {
            "max_depth": MAX_DEPTH,
            "restart_every_n_hops": RESTART_EVERY_N_HOPS,
            "with_visited": WITH_VISITED,
            "deduplicate": DEDUPLICATE,
            "separate_restarts": SEPARATE_RESTARTS,
        },
        "word2vec": {
            **WORD2VEC,
            "seed": word2vec_seed,
            **({"epochs": word2vec_epochs} if word2vec_epochs else {}),
            **({"workers": word2vec_workers} if word2vec_workers else {}),
        },
        "environment": environment_manifest(),
        "dataset": dataset_manifest(test_cases),
    }
    write_json(output_dir / "manifest.json", manifest)

    statistics: List[CorpusStatistics] = []
    vector_paths: Dict[str, List[Path]] = {
        variant.name: [] for variant in variants
    }
    try:
        for tc_index, tc in enumerate(test_cases, start=1):
            print(f"[{tc_index}/{len(test_cases)}] Loading {tc}", flush=True)
            tc_root = DATA_ROOT / tc / "synthetic_ontology"
            entities = load_entities(tc_root / "dgl-ke-graph/data/entities.dict")
            graph = load_graph(tc_root / "graph.nt")

            for variant in variants:
                print(
                    f"[{tc}] {variant.name}: extracting {budget} walks/root",
                    flush=True,
                )
                corpus, raw_walks, extraction_seconds = extract_corpus(
                    graph, entities, variant, budget, walk_seed
                )
                corpus_path = corpora_dir / f"{variant.name}_{tc}.tsv.gz"
                write_corpus_gzip(corpus_path, entities, corpus)

                print(f"[{tc}] {variant.name}: training Word2Vec", flush=True)
                embeddings, training_seconds = train_embeddings(
                    corpus,
                    entities,
                    word2vec_seed,
                    epochs=word2vec_epochs,
                    workers=word2vec_workers,
                )
                vector_path = per_tc_vectors / f"{variant.name}_{tc}.txt"
                write_vectors(vector_path, entities, embeddings)
                vector_paths[variant.name].append(vector_path)
                statistics.append(
                    corpus_statistics(
                        tc=tc,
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

        write_statistics(output_dir / "corpus_statistics.csv", statistics)
        vectors: List[VectorTuple] = []
        for variant in variants:
            merged = output_dir / "vectors" / f"{variant.name}_all.txt"
            merge_vectors(vector_paths[variant.name], merged)
            vectors.append(VectorTuple(variant.name, str(merged)))

        coverage = validate_evaluation_coverage(test_cases, vectors)
        write_json(output_dir / "evaluation_coverage.json", coverage)
        print("Running unchanged DL evaluation framework", flush=True)
        EvaluationManager(test_directory=str(DATA_ROOT)).evaluate(
            vector_names_and_files=vectors,
            result_directory=str(output_dir / "evaluation"),
            tc_collection=set(test_cases),
        )
        evaluation_validation = validate_evaluation_outputs(
            output_dir / "evaluation", variants, coverage
        )
        write_json(
            output_dir / "evaluation_validation.json", evaluation_validation
        )

        manifest.update(
            {
                "status": "complete",
                "completed_utc": utc_now(),
                "statistics_sha256": sha256_file(
                    output_dir / "corpus_statistics.csv"
                ),
                "evaluation_validation": evaluation_validation,
            }
        )
        write_json(output_dir / "manifest.json", manifest)
        write_json(
            output_dir / "COMPLETED.json",
            {
                "completed_utc": manifest["completed_utc"],
                "pilot": pilot,
                "note": "Technical artifact only; no configuration selection.",
            },
        )
        print(f"Completed artifacts: {output_dir}", flush=True)
        print("Do not use pilot accuracy to revise the frozen design.", flush=True)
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
        write_json(output_dir / "manifest.json", manifest)
        raise


def resume_evaluation(output_dir: Path) -> None:
    """Finish coverage and evaluation for a fully trained failed slice."""
    manifest_path = output_dir / "manifest.json"
    statistics_path = output_dir / "corpus_statistics.csv"
    if not manifest_path.is_file() or not statistics_path.is_file():
        raise FileNotFoundError(
            "The existing slice lacks its manifest or corpus statistics"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") == "complete":
        raise ValueError(f"Slice is already complete: {output_dir}")
    test_cases = tuple(manifest["test_cases"])
    vectors = [
        VectorTuple(
            variant.name,
            str(output_dir / "vectors" / f"{variant.name}_all.txt"),
        )
        for variant in VARIANTS
    ]
    for vector in vectors:
        if not Path(vector.vector_path).is_file():
            raise FileNotFoundError(vector.vector_path)
    evaluation_dir = output_dir / "evaluation"
    if evaluation_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing evaluation: {evaluation_dir}"
        )

    manifest.update(
        {
            "status": "resuming_evaluation",
            "evaluation_resumed_utc": utc_now(),
            "previous_error": manifest.get("error"),
        }
    )
    write_json(manifest_path, manifest)
    try:
        coverage = validate_evaluation_coverage(test_cases, vectors)
        write_json(output_dir / "evaluation_coverage.json", coverage)
        print("Running unchanged DL evaluation framework", flush=True)
        EvaluationManager(test_directory=str(DATA_ROOT)).evaluate(
            vector_names_and_files=vectors,
            result_directory=str(evaluation_dir),
            tc_collection=set(test_cases),
        )
        validation = validate_evaluation_outputs(
            evaluation_dir, VARIANTS, coverage
        )
        write_json(output_dir / "evaluation_validation.json", validation)
        manifest.update(
            {
                "status": "complete",
                "completed_utc": utc_now(),
                "resumed_without_retraining": True,
                "statistics_sha256": sha256_file(statistics_path),
                "evaluation_validation": validation,
            }
        )
        for key in ("error", "error_type", "traceback", "failed_utc"):
            manifest.pop(key, None)
        write_json(manifest_path, manifest)
        write_json(
            output_dir / "COMPLETED.json",
            {
                "completed_utc": manifest["completed_utc"],
                "pilot": bool(manifest.get("pilot")),
                "resumed_without_retraining": True,
                "note": "Technical artifact only; no configuration selection.",
            },
        )
        print(f"Completed existing artifacts: {output_dir}", flush=True)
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
        write_json(manifest_path, manifest)
        raise


def parse_csv_values(raw: str, allowed: Sequence, converter):
    values = tuple(converter(value.strip()) for value in raw.split(",") if value.strip())
    invalid = set(values) - set(allowed)
    if not values or invalid:
        raise argparse.ArgumentTypeError(f"Invalid values {sorted(invalid)}")
    return values


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    mode = result.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument(
        "--full-study",
        action="store_true",
        help="Explicitly authorize execution of frozen full-study slices.",
    )
    mode.add_argument(
        "--resume-evaluation",
        type=Path,
        help="Evaluate an existing fully trained failed slice without retraining.",
    )
    result.add_argument("--dry-run", action="store_true")
    result.add_argument(
        "--test-cases",
        default=",".join(TEST_CASES),
        help="Comma-separated frozen test cases for a resumable full-study slice.",
    )
    result.add_argument(
        "--budgets",
        default=",".join(map(str, WALK_BUDGETS)),
        help="Comma-separated frozen budgets for a resumable full-study slice.",
    )
    result.add_argument(
        "--seeds",
        default=",".join(map(str, MASTER_SEEDS)),
        help="Comma-separated frozen master seeds for a resumable full-study slice.",
    )
    result.add_argument(
        "--output-root", type=Path, default=ROOT / OUTPUT_DIRECTORY
    )
    return result


def main() -> None:
    validate_frozen_design()
    args = parser().parse_args()
    args.output_root = args.output_root.resolve()
    if args.resume_evaluation is not None:
        if args.dry_run:
            raise SystemExit("--resume-evaluation cannot be a dry run")
        resume_evaluation(args.resume_evaluation.resolve())
        return
    if args.pilot:
        test_cases = ("tc09",)
        budgets = (4,)
        seeds = (42,)
        run_name = "pilot_seed_42_budget_004_tc09"
    else:
        test_cases = parse_csv_values(args.test_cases, TEST_CASES, str)
        budgets = parse_csv_values(args.budgets, WALK_BUDGETS, int)
        seeds = parse_csv_values(args.seeds, MASTER_SEEDS, int)
        run_name = None

    plan = {
        "pilot": args.pilot,
        "test_cases": list(test_cases),
        "budgets": list(budgets),
        "master_seeds": list(seeds),
        "variants": [variant.name for variant in VARIANTS],
        "slices": len(budgets) * len(seeds),
        "embedding_trainings": (
            len(test_cases) * len(budgets) * len(seeds) * len(VARIANTS)
        ),
        "output_root": str(args.output_root),
    }
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        print("Dry run only: no files written and no models trained.")
        return

    for seed in seeds:
        for budget in budgets:
            if run_name is not None:
                output_dir = args.output_root / run_name
            else:
                output_dir = (
                    args.output_root / f"seed_{seed}" / f"budget_{budget:03d}"
                )
            run_slice(
                test_cases=test_cases,
                master_seed=seed,
                budget=budget,
                output_dir=output_dir,
                pilot=args.pilot,
            )


if __name__ == "__main__":
    main()
