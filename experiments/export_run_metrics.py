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

    recovered_path = args.results / "recovered-matching.csv"
    recovered = {
        row["task_id"]: row for row in read_csv(recovered_path)
    } if recovered_path.is_file() else {}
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
            if row["task_id"] in recovered:
                item = recovered.pop(row["task_id"])
                recovered_tokens = int(item["training_tokens"])
                recovered_sentences = int(item["training_sentences"])
                removed_tokens = int(extraction["tokens"]) - recovered_tokens
                removed_sentences = int(extraction["sentences"]) - recovered_sentences
                minimum = int(extraction["min_sentence_length"])
                maximum = int(extraction["max_sentence_length"])
                if not (
                    0 <= int(token_limit) - recovered_tokens < maximum
                    and minimum * removed_sentences <= removed_tokens <= maximum * removed_sentences
                    and minimum * recovered_sentences <= recovered_tokens <= maximum * recovered_sentences
                ):
                    raise ValueError(f"Invalid recovered corpus counts for {row['task_id']}")
                if metadata is not None and (tokens, sentences) != (recovered_tokens, recovered_sentences):
                    raise ValueError(f"Recovered counts disagree with metadata for {row['task_id']}")
                tokens, sentences = recovered_tokens, recovered_sentences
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
    if recovered:
        raise ValueError(f"Recovered counts have no token-limited run: {sorted(recovered)}")
    write_csv(args.output, output)


if __name__ == "__main__":
    main()
