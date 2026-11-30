#!/usr/bin/env python3
"""Fail-fast validation of every input required by the final design."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_DESIGN = Path(__file__).resolve().parent / "design.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def required_inputs(repository: Path, design: dict) -> list[tuple[str, Path]]:
    result: list[tuple[str, Path]] = []
    for dataset in design["datasets"]["dlcc"]:
        root = repository / "DL-TC-Generator/results/v1/synthetic_ontology" / dataset / "synthetic_ontology"
        result.extend(
            (
                (f"{dataset}:graph", root / "graph.nt"),
                (f"{dataset}:entities", root / "dgl-ke-graph/data/entities.dict"),
                (f"{dataset}:train", root / "1000/train_test/train.txt"),
                (f"{dataset}:test", root / "1000/train_test/test.txt"),
            )
        )
    for dataset in design["datasets"]["external"]:
        root = repository / "data/LOD_ML_Datasets" / dataset / "prepared"
        result.extend(
            (
                (f"{dataset}:graph", root / "graph_clean.nt"),
                (f"{dataset}:train", root / "train.txt"),
                (f"{dataset}:test", root / "test.txt"),
                (f"{dataset}:manifest", root / "manifest.json"),
            )
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, default=REPOSITORY)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-hashes", action="store_true")
    args = parser.parse_args()
    design = json.loads(args.design.read_text(encoding="utf-8"))
    inputs = required_inputs(args.repository.resolve(), design)
    missing = [str(path) for _, path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing final-study inputs:\n" + "\n".join(missing))
    files = []
    for label, path in inputs:
        relative = path.relative_to(args.repository.resolve())
        files.append(
            {
                "label": label,
                "path": str(relative),
                "bytes": path.stat().st_size,
                **({} if args.skip_hashes else {"sha256": sha256(path)}),
            }
        )
    manifest = {
        "design_id": design["design_id"],
        "repository": str(args.repository.resolve()),
        "files": files,
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
    }
    rendered = json.dumps(manifest, indent=2) + "\n"
    if args.output:
        if args.output.exists():
            raise FileExistsError(f"Refusing to overwrite {args.output}")
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
