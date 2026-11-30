"""Machine-readable constants for the frozen confirmatory design.

Import this module from the Gate-2 orchestration script instead of repeating
parameters.  Running it directly performs configuration-only validation and
does not train embeddings or reveal confirmatory results.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Final, Tuple


FREEZE_DATE: Final = "2026-10-29; revised 2026-11-06 12:59 CET"
OUTPUT_DIRECTORY: Final = Path(
    "1experiments/results/primary/confirmatory_main_study"
)
TEST_CASES: Final[Tuple[str, ...]] = tuple(
    f"tc{index:02d}" for index in range(1, 13)
)
MASTER_SEEDS: Final[Tuple[int, ...]] = tuple(range(42, 52))
WALK_BUDGETS: Final[Tuple[int, ...]] = (4, 20, 100)
RESTART_PROBABILITIES: Final[Tuple[float, ...]] = (0.25, 0.50, 0.75)

MAX_DEPTH: Final = 4
RESTART_EVERY_N_HOPS: Final = 1
WITH_VISITED: Final = False
DEDUPLICATE: Final = False
SEPARATE_RESTARTS: Final = False

WORD2VEC = {
    "sg": 1,
    "vector_size": 64,
    "window": 5,
    "shrink_windows": True,
    "epochs": 5,
    "sample": 0.0,
    "min_count": 0,
    "workers": 1,
}

BOOTSTRAP_RESAMPLES: Final = 10_000
ANALYSIS_SEED: Final = 20261029


def derive_seed(master_seed: int, namespace: str) -> int:
    """Derive a stable uint32 seed without using Python's randomized hash."""
    if master_seed not in MASTER_SEEDS:
        raise ValueError(f"Unknown confirmatory master seed: {master_seed}")
    if namespace not in {"walk", "word2vec"}:
        raise ValueError(f"Unknown seed namespace: {namespace}")
    material = f"restart-rdf2vec\0{master_seed}\0{namespace}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:4], "big")


def validate() -> None:
    assert len(TEST_CASES) == 12 and len(set(TEST_CASES)) == 12
    assert len(MASTER_SEEDS) == 10 and len(set(MASTER_SEEDS)) == 10
    assert WALK_BUDGETS == tuple(sorted(WALK_BUDGETS))
    assert all(0.0 < probability < 1.0 for probability in RESTART_PROBABILITIES)
    assert not WITH_VISITED and not DEDUPLICATE and not SEPARATE_RESTARTS
    assert BOOTSTRAP_RESAMPLES == 10_000
    derived = {
        derive_seed(master_seed, namespace)
        for master_seed in MASTER_SEEDS
        for namespace in ("walk", "word2vec")
    }
    assert len(derived) == 2 * len(MASTER_SEEDS)
    for master_seed in MASTER_SEEDS:
        for namespace in ("walk", "word2vec"):
            first = derive_seed(master_seed, namespace)
            second = derive_seed(master_seed, namespace)
            assert first == second
            assert 0 <= first < 2**32


if __name__ == "__main__":
    validate()
    print("Frozen design validation: PASS")
    for seed in MASTER_SEEDS:
        print(
            f"master={seed} walk={derive_seed(seed, 'walk')} "
            f"word2vec={derive_seed(seed, 'word2vec')}"
        )
