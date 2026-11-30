"""Run the final-study plan locally in extraction, main, then ablation order."""
import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

from validate_inputs import REPOSITORY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    environment = {**os.environ, "PYTHONHASHSEED": "0"}
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        environment[variable] = "1"

    scripts = Path(__file__).resolve().parent
    stages = (
        ("extraction_tasks.tsv", "run_extract_task.py"),
        ("main_training_tasks.tsv", "run_train_task.py"),
        ("dimension_training_tasks.tsv", "run_train_task.py"),
    )
    tasks = 0
    for table_name, script in stages:
        table = args.plan / table_name
        with table.open(newline="", encoding="utf-8") as handle:
            for index, row in enumerate(csv.DictReader(handle, delimiter="\t")):
                if args.dataset and args.dataset.lower() != row["dataset"].lower():
                    continue
                if args.budget is not None and args.budget != int(row["budget"]):
                    continue
                if args.seed is not None and args.seed != int(row["master_seed"]):
                    continue
                subprocess.run(
                    [
                        sys.executable, str(scripts / script), "--task-table", str(table.resolve()),
                        "--array-index", str(index), "--output-root", str(args.output_root.resolve()),
                    ],
                    cwd=REPOSITORY, env=environment, check=True,
                )
                tasks += 1
    if not tasks:
        parser.error("No tasks match the filters")


if __name__ == "__main__":
    main()
