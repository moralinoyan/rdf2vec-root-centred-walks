#!/usr/bin/env python3
"""Train and evaluate one final-study model from a generated task row."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec
from sklearn.svm import LinearSVC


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
from run_confirmatory_study import load_entities, sha256_file, utc_now  # noqa: E402
from run_external_validation import labelled_entities  # noqa: E402


TOKEN_PATTERN = re.compile(r'"(?:\\.|[^"\\])*"(?:@[A-Za-z0-9-]+|\^\^\S+)?|\S+')


def configure_csv_field_size_limit() -> int:
    """Raise Python's small CSV default while respecting the platform C long."""
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return limit
        except OverflowError:
            limit //= 10


CSV_FIELD_SIZE_LIMIT = configure_csv_field_size_limit()


def read_task(path: Path, index: int) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as handle:
        for current, row in enumerate(csv.DictReader(handle, delimiter="\t")):
            if current == index:
                if row["stage"] not in {"pilot", "train_main", "train_dimension"}:
                    raise ValueError(f"Expected training task, got {row['stage']}")
                return row
    raise IndexError(f"Task index {index} is outside {path}")


def iter_corpus_rows(path: Path) -> Iterator[tuple[str, int, tuple[str, ...]]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != ["root", "walk_index", "tokens"]:
            raise ValueError(f"Unexpected corpus header in {path}: {reader.fieldnames}")
        for row in reader:
            tokens = tuple(TOKEN_PATTERN.findall(row["tokens"]))
            if not tokens:
                raise ValueError(f"Empty sentence in {path}: {row['root']}/{row['walk_index']}")
            yield row["root"], int(row["walk_index"]), tokens


class SentenceCorpus:
    def __init__(self, path: Path):
        self.path = path

    def __iter__(self):
        for _, _, tokens in iter_corpus_rows(self.path):
            yield list(tokens)


class EpochProgress(CallbackAny2Vec):
    def __init__(self, epochs: int):
        self.epochs = epochs
        self.completed = 0
        self.started = time.perf_counter()

    def on_epoch_begin(self, model):
        print(
            f"[word2vec] epoch={self.completed + 1}/{self.epochs} started",
            flush=True,
        )

    def on_epoch_end(self, model):
        self.completed += 1
        elapsed = time.perf_counter() - self.started
        rate = self.completed / elapsed if elapsed else 0.0
        remaining = (self.epochs - self.completed) / rate if rate else 0.0
        print(
            f"[word2vec] epoch={self.completed}/{self.epochs} complete "
            f"percent={100.0 * self.completed / self.epochs:.1f} "
            f"elapsed_seconds={elapsed:.1f} eta_seconds={remaining:.1f}",
            flush=True,
        )


def token_count(path: Path) -> int:
    return sum(len(tokens) for _, _, tokens in iter_corpus_rows(path))


def matching_seed(row: dict[str, str]) -> bytes:
    material = (
        f"ba-final-match\0{row['dataset']}\0{row['master_seed']}\0"
        f"{row['budget']}\0{row['walker']}"
    )
    return hashlib.sha256(material.encode("utf-8")).digest()


def priority(seed: bytes, root: str, walk_index: int) -> int:
    digest = hashlib.blake2b(
        f"{root}\0{walk_index}".encode("utf-8"), key=seed, digest_size=8
    ).digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def prepare_matched_corpus(source: Path, target: Path, limit: int, row: dict[str, str], scratch: Path) -> dict[str, int]:
    database = scratch / f"match-{row['task_id']}.sqlite"
    if database.exists():
        database.unlink()
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("CREATE TABLE sentences (ordinal INTEGER PRIMARY KEY, length INTEGER NOT NULL, priority INTEGER NOT NULL, mandatory INTEGER NOT NULL)")
    seed = matching_seed(row)
    total = 0
    rows = []
    previous_root = None
    ordinal = 0
    for root, walk_index, tokens in iter_corpus_rows(source):
        mandatory = int(root != previous_root)
        previous_root = root
        length = len(tokens)
        total += length
        rows.append((ordinal, length, priority(seed, root, walk_index), mandatory))
        ordinal += 1
        if len(rows) >= 10000:
            connection.executemany("INSERT INTO sentences VALUES (?, ?, ?, ?)", rows)
            rows.clear()
    if rows:
        connection.executemany("INSERT INTO sentences VALUES (?, ?, ?, ?)", rows)
    connection.commit()
    if total <= limit:
        shutil.copy2(source, target)
        connection.close()
        database.unlink()
        return {"source_tokens": total, "matched_tokens": total, "removed_sentences": 0}

    connection.execute("CREATE TABLE removed (ordinal INTEGER PRIMARY KEY)")
    current = total
    removed = []
    removed_count = 0
    for ordinal_value, length in connection.execute(
        "SELECT ordinal, length FROM sentences WHERE mandatory=0 ORDER BY priority, ordinal"
    ):
        if current <= limit:
            break
        current -= int(length)
        removed.append((int(ordinal_value),))
        removed_count += 1
        if len(removed) >= 10000:
            connection.executemany("INSERT INTO removed VALUES (?)", removed)
            removed.clear()
    if removed:
        connection.executemany("INSERT INTO removed VALUES (?)", removed)
    connection.commit()
    if current > limit:
        raise ValueError(f"Cannot reach token limit {limit}; minimum retained corpus has {current} tokens")

    removed_cursor = iter(connection.execute("SELECT ordinal FROM removed ORDER BY ordinal"))
    next_removed = next(removed_cursor, None)
    with gzip.open(target, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("root", "walk_index", "tokens"))
        for current_ordinal, (root, walk_index, tokens) in enumerate(iter_corpus_rows(source)):
            if next_removed is not None and current_ordinal == next_removed[0]:
                next_removed = next(removed_cursor, None)
                continue
            writer.writerow((root, walk_index, " ".join(tokens)))
    connection.close()
    database.unlink()
    actual = token_count(target)
    if actual != current or actual > limit:
        raise AssertionError(f"Matched token verification failed: expected={current}, actual={actual}, limit={limit}")
    return {"source_tokens": total, "matched_tokens": actual, "removed_sentences": removed_count}


def paths_for_dataset(repository: Path, design: dict[str, Any], dataset: str):
    if dataset in design["datasets"]["dlcc"]:
        root = repository / "DL-TC-Generator/results/v1/synthetic_ontology" / dataset / "synthetic_ontology"
        return (
            load_entities(root / "dgl-ke-graph/data/entities.dict"),
            root / "1000/train_test/train.txt",
            root / "1000/train_test/test.txt",
        )
    root = repository / "data/LOD_ML_Datasets" / dataset / "prepared"
    return labelled_entities(root), root / "train.txt", root / "test.txt"


def corpus_directory(output_root: Path, row: dict[str, str], walker: str) -> Path:
    return output_root / "corpora" / row["dataset"].lower() / f"seed_{int(row['master_seed'])}" / f"budget_{int(row['budget']):04d}" / walker


def model_directory(output_root: Path, row: dict[str, str]) -> Path:
    return output_root / "models" / row["stage"] / row["dataset"].lower() / f"seed_{int(row['master_seed'])}" / f"budget_{int(row['budget']):04d}" / row["walker"] / f"dim_{int(row['vector_size'])}" / row["corpus_mode"]


def read_labels(path: Path) -> tuple[list[str], np.ndarray]:
    entities: list[str] = []
    labels: list[int] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"Malformed label row {path}:{line_number}")
        entities.append(parts[0].strip("<>"))
        labels.append(int(parts[1]))
    return entities, np.asarray(labels, dtype=int)


def classifier_seed(row: dict[str, str]) -> int:
    payload = f"ba-final-classifier\0{row['master_seed']}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def evaluation_matrix(
    embeddings: np.ndarray,
    index: dict[str, int],
    labelled_entities: list[str],
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Match the historical DLCC evaluator's missing-vector semantics.

    Some generated DLCC gold standards contain individuals that are absent
    from graph.nt/entities.dict.  The upstream evaluation framework records
    these as missing URLs and evaluates the remaining rows.  Keep exactly
    that behavior here instead of failing after Word2Vec training.
    """
    available_positions: list[int] = []
    available_labels: list[int] = []
    missing: list[str] = []
    for entity, label in zip(labelled_entities, labels):
        position = index.get(entity)
        if position is None:
            missing.append(entity)
        else:
            available_positions.append(position)
            available_labels.append(int(label))
    if not available_positions:
        raise ValueError("No labelled entities have embeddings")
    return (
        np.asarray(embeddings[available_positions], dtype=np.float64),
        np.asarray(available_labels, dtype=int),
        sorted(set(missing)),
    )


def train(row: dict[str, str], design: dict[str, Any], repository: Path, output_root: Path) -> None:
    target = model_directory(output_root, row)
    if (target / "COMPLETED.json").is_file():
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

    print(
        f"[start] task={row['task_id']} stage={row['stage']} dataset={row['dataset']} "
        f"walker={row['walker']} seed={row['master_seed']} budget={row['budget']} "
        f"dimension={row['vector_size']} mode={row['corpus_mode']}",
        flush=True,
    )

    source_dir = corpus_directory(output_root, row, row["walker"])
    if not (source_dir / "COMPLETED.json").is_file():
        raise FileNotFoundError(f"Source corpus is incomplete: {source_dir}")
    source = source_dir / "corpus.tsv.gz"
    source_stats = json.loads((source_dir / "statistics.json").read_text(encoding="utf-8"))
    print("[phase] validating source corpus hash", flush=True)
    if sha256_file(source) != source_stats["corpus_sha256"]:
        raise ValueError(f"Source corpus hash mismatch: {source}")
    print("[phase] source corpus validated", flush=True)

    corpus = source
    matching = None
    if row["corpus_mode"] == "random_matched":
        random_dir = corpus_directory(output_root, row, "random")
        if not (random_dir / "COMPLETED.json").is_file():
            raise FileNotFoundError(f"Random corpus is incomplete: {random_dir}")
        random_stats = json.loads((random_dir / "statistics.json").read_text(encoding="utf-8"))
        scratch = Path(os.environ.get("TMPDIR", str(partial)))
        corpus = partial / "matched_corpus.tsv.gz"
        print("[phase] creating deterministic token-matched corpus", flush=True)
        matching = prepare_matched_corpus(source, corpus, int(random_stats["tokens"]), row, scratch)
        print(
            f"[phase] token matching complete tokens={matching['matched_tokens']}",
            flush=True,
        )
    elif row["corpus_mode"] != "native":
        raise ValueError(f"Unknown corpus mode: {row['corpus_mode']}")

    entities, train_path, test_path = paths_for_dataset(repository, design, row["dataset"])
    configuration = design["word2vec"]
    vector_size = int(row["vector_size"])
    word2vec_seed = derive_seed(int(row["master_seed"]), "word2vec")
    model = Word2Vec(
        sg=1,
        vector_size=vector_size,
        window=int(configuration["window"]),
        epochs=int(configuration["epochs"]),
        workers=int(configuration["workers"]),
        negative=int(configuration["negative"]),
        min_count=int(configuration["min_count"]),
        sample=float(configuration["sample"]),
        shrink_windows=bool(configuration["shrink_windows"]),
        seed=word2vec_seed,
    )
    sentences = SentenceCorpus(corpus)
    started = time.perf_counter()
    print("[phase] building Word2Vec vocabulary", flush=True)
    model.build_vocab(sentences)
    print(
        f"[phase] vocabulary complete sentences={model.corpus_count} "
        f"vocabulary={len(model.wv)}",
        flush=True,
    )
    model.train(
        sentences,
        total_examples=model.corpus_count,
        epochs=model.epochs,
        callbacks=[EpochProgress(model.epochs)],
    )
    training_seconds = time.perf_counter() - started
    print(f"[phase] Word2Vec complete seconds={training_seconds:.1f}", flush=True)
    missing = [entity for entity in entities if entity not in model.wv]
    if missing:
        raise ValueError(f"Missing requested embeddings: {missing[:5]}")
    embeddings = np.asarray([model.wv[entity] for entity in entities], dtype=np.float32)
    vector_path = partial / "embeddings.npy"
    entity_path = partial / "entities.txt"
    np.save(vector_path, embeddings, allow_pickle=False)
    entity_path.write_text("\n".join(entities) + "\n", encoding="utf-8")

    index = {entity: position for position, entity in enumerate(entities)}
    train_entities, train_labels = read_labels(train_path)
    test_entities, test_labels = read_labels(test_path)
    # The historical text-vector evaluation parsed values as float64.  Keep
    # that numerical behavior for LinearSVC while storing embeddings compactly
    # as float32 on disk.
    train_matrix, train_labels, missing_train = evaluation_matrix(
        embeddings, index, train_entities, train_labels
    )
    test_matrix, test_labels, missing_test = evaluation_matrix(
        embeddings, index, test_entities, test_labels
    )
    classifier = LinearSVC(random_state=classifier_seed(row))
    classifier_started = time.perf_counter()
    print(
        f"[phase] classifier train_rows={len(train_labels)} test_rows={len(test_labels)} "
        f"missing_train={len(missing_train)} missing_test={len(missing_test)}",
        flush=True,
    )
    classifier.fit(train_matrix, train_labels)
    accuracy = float(classifier.score(test_matrix, test_labels))
    classifier_seconds = time.perf_counter() - classifier_started

    result = {
        "status": "complete",
        "completed_utc": utc_now(),
        "design_id": design["design_id"],
        "task": row,
        "word2vec_seed": word2vec_seed,
        "classifier_seed": classifier_seed(row),
        "word2vec": {**configuration, "vector_size": vector_size},
        "source_corpus": str(source),
        "source_corpus_sha256": source_stats["corpus_sha256"],
        "trained_corpus": str(corpus),
        "trained_corpus_sha256": sha256_file(corpus),
        "matching": matching,
        "training_seconds": training_seconds,
        "classifier": "sklearn.svm.LinearSVC",
        "classifier_seconds": classifier_seconds,
        "accuracy": accuracy,
        "evaluation_coverage": {
            "train_required": len(train_entities),
            "train_available": len(train_entities) - len(missing_train),
            "test_required": len(test_entities),
            "test_available": len(test_entities) - len(missing_test),
            "missing_train_entities": missing_train,
            "missing_test_entities": missing_test,
            "missing_entities": sorted(set(missing_train) | set(missing_test)),
        },
        "embeddings_shape": list(embeddings.shape),
        "embeddings_sha256": sha256_file(vector_path),
        "entities_sha256": sha256_file(entity_path),
    }
    (partial / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (partial / "COMPLETED.json").write_text(json.dumps({"status": "complete", "task_id": row["task_id"], "completed_utc": result["completed_utc"]}, indent=2) + "\n", encoding="utf-8")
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
    design = json.loads(args.design.read_text(encoding="utf-8"))
    if args.dry_run:
        print(json.dumps({"task": row, "target": str(model_directory(args.output_root, row))}, indent=2))
        return
    try:
        train(row, design, args.repository.resolve(), args.output_root.resolve())
    except BaseException as error:
        target = model_directory(args.output_root.resolve(), row)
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
