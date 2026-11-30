"""Download and verify the exact SW4ML inputs used in the study."""
import argparse
import csv
import shutil
from pathlib import Path
from urllib.request import urlopen

from validate_inputs import REPOSITORY, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("AIFB", "AM", "BGS", "MUTAG"))
    args = parser.parse_args()
    sources = REPOSITORY / "data/LOD_ML_Datasets/sources.csv"
    with sources.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            relative = Path(row["path"])
            if args.datasets and relative.parts[2] not in args.datasets:
                continue
            target = REPOSITORY / relative
            if target.exists():
                if sha256(target) != row["sha256"]:
                    raise ValueError(f"Existing input differs from the study input: {relative}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".download")
            print(f"Downloading {relative}", flush=True)
            try:
                with urlopen(row["url"], timeout=60) as response, temporary.open("wb") as output:
                    shutil.copyfileobj(response, output)
                if sha256(temporary) != row["sha256"]:
                    raise ValueError(f"Download differs from the study input: {relative}")
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
