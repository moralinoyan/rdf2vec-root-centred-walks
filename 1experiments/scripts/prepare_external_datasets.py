"""Prepare leakage-controlled SW4ML graphs and fixed train/test splits.

The script never modifies files below ``raw/``.  It converts all graph inputs to
N-Triples, removes predeclared target/proxy predicates, normalizes the supplied
TSV splits, and writes an audit manifest with hashes and entity coverage.

Run from the repository root::

    .venv/bin/python 1experiments/scripts/prepare_external_datasets.py
"""

from __future__ import annotations

import csv
import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.parser import create_input_source
from rdflib.plugins.parsers.notation3 import RDFSink, SinkParser
from rdflib.plugins.serializers.nt import _quoteLiteral


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data/LOD_ML_Datasets"


@dataclass(frozen=True)
class Dataset:
    name: str
    graph_files: tuple[str, ...]
    graph_formats: tuple[str, ...]
    train_file: str
    test_file: str
    entity_column: str
    label_column: str
    excluded_predicates: tuple[str, ...]


DATASETS = (
    Dataset(
        name="AIFB",
        graph_files=("raw/aifb_fixed_complete.nt",),
        graph_formats=("nt",),
        train_file="trainingSet.tsv",
        test_file="testSet.tsv",
        entity_column="person",
        label_column="label_affiliation",
        excluded_predicates=(
            "http://swrc.ontoware.org/ontology#affiliation",
            "http://swrc.ontoware.org/ontology#employs",
        ),
    ),
    Dataset(
        name="AM",
        graph_files=(
            "raw/rdf_am-data.ttl",
            "raw/rdf_am-people.ttl",
            "raw/rdf_am-thesaurus.ttl",
        ),
        graph_formats=("turtle", "turtle", "turtle"),
        train_file="trainingSet.tsv",
        test_file="testSet.tsv",
        entity_column="proxy",
        label_column="label_cateogory",
        excluded_predicates=(
            "http://purl.org/collections/nl/am/objectCategory",
            "http://purl.org/collections/nl/am/material",
        ),
    ),
    Dataset(
        name="BGS",
        graph_files=("raw/completeDataset.nt",),
        graph_formats=("nt",),
        train_file="trainingSet(lith).tsv",
        test_file="testSet(lith).tsv",
        entity_column="rock",
        label_column="label_lithogenesis",
        excluded_predicates=(
            "http://data.bgs.ac.uk/ref/Lexicon/hasLithogenesis",
            "http://data.bgs.ac.uk/ref/Lexicon/hasLithogenesisDescription",
        ),
    ),
    Dataset(
        name="MUTAG",
        graph_files=("raw/carcinogenesis.owl",),
        graph_formats=("xml",),
        train_file="trainingSet.tsv",
        test_file="testSet.tsv",
        entity_column="bond",
        label_column="label_mutagenic",
        excluded_predicates=(
            "http://dl-learner.org/carcinogenesis#isMutagenic",
        ),
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nt_term(node) -> str:
    if isinstance(node, URIRef):
        return f"<{node}>"
    if isinstance(node, BNode):
        return f"_:{node}"
    if isinstance(node, Literal):
        return _quoteLiteral(node)
    raise TypeError(f"Unsupported RDF node: {type(node)!r}")


class StreamingGraph:
    """Minimal graph facade used by RDFLib's Turtle parser."""

    class Store:
        formula_aware = False

    store = Store()

    def __init__(self, output, excluded: set[str], entities: set[str]):
        self.output = output
        self.excluded = excluded
        self.entities = entities
        self.triples = 0
        self.removed = 0
        self.present_entities: set[str] = set()

    @staticmethod
    def absolutize(uri: str) -> str:
        return uri

    @staticmethod
    def bind(prefix, namespace) -> None:
        return None

    def add(self, triple) -> None:
        subject, predicate, obj = triple
        self.triples += 1
        if str(subject) in self.entities:
            self.present_entities.add(str(subject))
        if str(obj) in self.entities:
            self.present_entities.add(str(obj))
        if str(predicate) in self.excluded:
            self.removed += 1
            return
        self.output.write(
            f"{nt_term(subject)} {nt_term(predicate)} {nt_term(obj)} .\n"
        )


def parse_turtle(path: Path, sink_graph: StreamingGraph, source_index: int) -> None:
    source = create_input_source(location=str(path))
    sink = RDFSink(sink_graph)
    # RDFLib otherwise uses a random UUID for generated blank-node identifiers.
    sink.uuid = hashlib.sha256(
        f"{path.name}:{source_index}".encode("utf-8")
    ).hexdigest()[:32]
    parser = SinkParser(sink, baseURI=path.resolve().as_uri(), turtle=True)
    stream = source.getCharacterStream() or source.getByteStream()
    parser.loadStream(stream)


def parse_nt(path: Path, sink_graph: StreamingGraph) -> None:
    # N-Triples inputs are already in the desired serialization. Preserve each
    # valid source line byte-for-byte apart from line endings; this is much more
    # memory- and time-efficient for the 220 MB BGS graph.
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split(" ", 2)
            if len(parts) != 3 or not parts[1].startswith("<"):
                raise ValueError(f"Invalid N-Triples at {path}:{line_number}")
            predicate = parts[1][1:-1]
            sink_graph.triples += 1
            subject = parts[0][1:-1] if parts[0].startswith("<") else None
            object_token = parts[2].split(" ", 1)[0]
            obj = object_token[1:-1] if object_token.startswith("<") else None
            if subject in sink_graph.entities:
                sink_graph.present_entities.add(subject)
            if obj in sink_graph.entities:
                sink_graph.present_entities.add(obj)
            if predicate in sink_graph.excluded:
                sink_graph.removed += 1
            else:
                sink_graph.output.write(stripped + "\n")


def parse_rdf_xml(path: Path, sink_graph: StreamingGraph) -> None:
    graph = Graph()
    graph.parse(path, format="xml")
    # Sorting makes the small MUTAG conversion deterministic.
    for triple in sorted(graph, key=lambda value: tuple(map(str, value))):
        sink_graph.add(triple)


def read_split(dataset: Dataset, filename: str) -> list[tuple[str, str]]:
    path = DATA_ROOT / dataset.name / filename
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if dataset.entity_column not in (reader.fieldnames or ()):
            raise ValueError(f"Missing entity column in {path}: {dataset.entity_column}")
        if dataset.label_column not in (reader.fieldnames or ()):
            raise ValueError(f"Missing label column in {path}: {dataset.label_column}")
        return [
            (row[dataset.entity_column].strip(), row[dataset.label_column].strip())
            for row in reader
        ]


def write_split(path: Path, rows: Sequence[tuple[str, str]], labels: dict[str, int]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for entity, label in rows:
            handle.write(f"<{entity}>\t{labels[label]}\n")


def prepare(dataset: Dataset) -> dict[str, object]:
    dataset_root = DATA_ROOT / dataset.name
    prepared = dataset_root / "prepared"
    prepared.mkdir(exist_ok=True)
    train = read_split(dataset, dataset.train_file)
    test = read_split(dataset, dataset.test_file)
    entities = {entity for entity, _ in train + test}
    if len(entities) != len(train) + len(test):
        raise ValueError(f"{dataset.name}: duplicate or overlapping split entities")
    label_values = sorted({label for _, label in train + test})
    labels = {label: index for index, label in enumerate(label_values)}
    write_split(prepared / "train.txt", train, labels)
    write_split(prepared / "test.txt", test, labels)

    graph_path = prepared / "graph_clean.nt"
    with graph_path.open("w", encoding="utf-8", newline="\n") as output:
        sink_graph = StreamingGraph(
            output, set(dataset.excluded_predicates), entities
        )
        for index, (relative, graph_format) in enumerate(
            zip(dataset.graph_files, dataset.graph_formats)
        ):
            source = dataset_root / relative
            if graph_format == "nt":
                parse_nt(source, sink_graph)
            elif graph_format == "turtle":
                parse_turtle(source, sink_graph, index)
            elif graph_format == "xml":
                parse_rdf_xml(source, sink_graph)
            else:
                raise ValueError(f"Unsupported format: {graph_format}")

    missing = sorted(entities - sink_graph.present_entities)
    manifest = {
        "dataset": dataset.name,
        "sources": [
            {
                "path": str((dataset_root / path).relative_to(ROOT)),
                "sha256": sha256(dataset_root / path),
            }
            for path in dataset.graph_files
        ],
        "excluded_predicates": list(dataset.excluded_predicates),
        "input_triples": sink_graph.triples,
        "removed_triples": sink_graph.removed,
        "output_triples": sink_graph.triples - sink_graph.removed,
        "train_instances": len(train),
        "test_instances": len(test),
        "classes": labels,
        "entities_present": len(entities) - len(missing),
        "entities_missing": missing,
        "outputs": {
            name: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
            for name, path in {
                "graph": graph_path,
                "train": prepared / "train.txt",
                "test": prepared / "test.txt",
            }.items()
        },
    }
    (prepared / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        default=",".join(dataset.name for dataset in DATASETS),
        help="Comma-separated subset (default: all)",
    )
    arguments = parser.parse_args()
    requested = {name.strip().upper() for name in arguments.datasets.split(",")}
    known = {dataset.name for dataset in DATASETS}
    if not requested or not requested <= known:
        raise ValueError(f"Datasets must be a non-empty subset of {sorted(known)}")
    manifests = []
    for dataset in DATASETS:
        if dataset.name not in requested:
            continue
        print(f"Preparing {dataset.name}", flush=True)
        manifest = prepare(dataset)
        manifests.append(manifest)
        print(
            f"  {manifest['output_triples']} triples; "
            f"{len(manifest['entities_missing'])} missing entities",
            flush=True,
        )
    if any(manifest["entities_missing"] for manifest in manifests):
        raise RuntimeError("At least one dataset has missing labelled entities")


if __name__ == "__main__":
    main()
