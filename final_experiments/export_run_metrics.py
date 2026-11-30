"""Join the corrected accuracy export with extraction and training corpus metadata."""
import argparse
import csv
import json
import tarfile
from pathlib import Path

from analyze_results import write_csv

KEY = ("dataset", "budget", "walker", "master_seed")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extractions = {
        tuple(row[field].lower() for field in KEY): row
        for row in read_csv(args.results / "corpus-statistics.csv")
    }
    matching = {}
    with tarfile.open(args.metadata, "r|gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith("/result.json"):
                continue
            result = json.load(archive.extractfile(member))
            matching[result["task"]["task_id"]] = result["matching"]

    random_limits = {
        (dataset, budget, seed): row["tokens"]
        for (dataset, budget, walker, seed), row in extractions.items()
        if walker == "random"
    }
    output = []
    for row in read_csv(args.results / "raw_seed_results.csv"):
        extraction = extractions[tuple(row[field].lower() for field in KEY)]
        tokens, sentences = extraction["tokens"], extraction["sentences"]
        token_limit = ""
        if row["corpus_mode"] == "random_matched":
            token_limit = random_limits[(row["dataset"].lower(), row["budget"], row["master_seed"])]
            metadata = matching.get(row["task_id"])
            if metadata is None:
                tokens, sentences = "", ""
            else:
                if int(tokens) != metadata["source_tokens"]:
                    raise ValueError(f"Source token count differs for {row['task_id']}")
                tokens = metadata["matched_tokens"]
                sentences = int(sentences) - metadata["removed_sentences"]
        output.append({
            **row,
            "extraction_task_id": extraction["task_id"],
            "extraction_seconds": extraction["extraction_seconds"],
            "native_tokens": extraction["tokens"],
            "native_sentences": extraction["sentences"],
            "training_tokens": tokens,
            "training_token_limit": token_limit,
            "training_sentences": sentences,
        })
    write_csv(args.output, output)


if __name__ == "__main__":
    main()
