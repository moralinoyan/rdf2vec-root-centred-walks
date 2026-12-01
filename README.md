# Root-Centred Walk Strategies for RDF2Vec

Restart, Lookahead, and Path-Count Sampling

Replication materials for Noyan Morali’s bachelor thesis. The study compares 15 RDF2Vec walker configurations on four SW4ML datasets and twelve DLCC test cases. Budgets 4, 20 and 100 cover all datasets. Budgets 500 and 1,000 cover the external datasets. The main study uses five seeds and 512-dimensional embeddings. The dimension ablation covers 32, 64, 128 and 256 dimensions at budget 100.

## Repository layout

| Path | Contents |
| --- | --- |
| `experiments/` | Dataset download and preparation, task planning, extraction, training and analysis |
| `config/` | Frozen study design and input checksums |
| `data/sw4ml/` | Benchmark sources and preparation notes |
| `results/` | Final per-run measurements and summaries |
| `requirements.txt` | Python dependency versions used for the experiments |

## Results

Start with [run_metrics.csv](results/run_metrics.csv). Each row gives the dataset, walker, budget, master seed, embedding dimension, corpus condition, test accuracy, timings and available corpus sizes. It contains 8,120 main runs and 5,568 ablation runs. The [result notes](results/README.md) define the columns and document the available metadata.

Recompute the accuracy and paired-difference summaries using Python alone:

```sh
python experiments/analyze_results.py \
  --raw-csv results/raw_seed_results.csv --output runs/published-analysis
```

## Source revisions

| Component | Source | Commit |
| --- | --- | --- |
| pyRDF2Vec | Thesis fork, branch `thesis-experiments`. The local submission bundle contains the checkout in `../pyRDF2Vec-fork`. | `f1685f0db5f87b6c6f1c5bfb5f69406ee7f0f5bd` |
| DL-TC-Generator | [janothan/DL-TC-Generator](https://github.com/janothan/DL-TC-Generator) | `8c8a937f807fc90dbc2528fe99bcf23be7f7b38e` |
| Evaluation helpers | [janothan/dl-evaluation-framework](https://github.com/janothan/dl-evaluation-framework) | `25edd326c9b2cf803844fac2c0b20ef81a87f379` |

The fork commit snapshots the local walker sources over upstream-derived base `46d421fa311b4d32060d6029adb0d21b4956b458`. The fork commit was created for this release after the cluster jobs ran. The graph hashes in all 4,200 archived extraction manifests match the reference inputs. Corpus hashes describe gzip files, whose headers include a creation timestamp. DLCC uses the existing v1 graph and split files checked in at the pinned generator revision. The final classifier is scikit-learn’s LinearSVC.

## Prepare the environment and inputs

Run these commands from the experiment repository. Use Python 3.9, the version used on bwUniCluster. Set `PYRDF2VEC_SOURCE` to the fork URL after publication or use the sibling checkout supplied with the local package.

```sh
git clone "${PYRDF2VEC_SOURCE:-../pyRDF2Vec-fork}" pyRDF2Vec
git -C pyRDF2Vec checkout --detach f1685f0db5f87b6c6f1c5bfb5f69406ee7f0f5bd
git clone https://github.com/janothan/DL-TC-Generator.git
git -C DL-TC-Generator checkout --detach 8c8a937f807fc90dbc2528fe99bcf23be7f7b38e
git clone https://github.com/janothan/dl-evaluation-framework.git
git -C dl-evaluation-framework checkout --detach 25edd326c9b2cf803844fac2c0b20ef81a87f379

python3.9 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt

python experiments/download_external.py
python experiments/prepare_external_datasets.py
mkdir -p runs
python experiments/validate_inputs.py --output runs/reproduced-inputs.json
```

The runners import the pinned package sources directly from their checkouts. The [external source list](data/sw4ml/sources.csv) records the SW4ML graph and split URLs with SHA-256 checksums. The [preparation notes](data/sw4ml/README.md) explain the predicate removals. Compare the file entries in the generated manifest with the [reference input checksums](config/input-checksums.json).

## Run the study

The [frozen design](config/design.json) generates the full task grid. The local runner can execute it in dependency order or run a small subset. For a smoke run, use AIFB at budget 4 and seed 42.

```sh
python experiments/generate_plan.py --output runs/final-plan
python experiments/run_study.py --plan runs/final-plan \
  --output-root runs/smoke --dataset AIFB --budget 4 --seed 42
```

Omit the dataset, budget and seed filters for the full grid. For parallel execution on a cluster, use the generated TSV tables and invoke `run_extract_task.py` or `run_train_task.py` with `--task-table`, zero-based `--array-index` and a shared `--output-root`. Complete extraction first so token-limited trainings have both the walker corpus and the paired Random corpus. Set `PYTHONHASHSEED=0` and cap BLAS/OpenMP threads to one per worker as in the local launcher. High budgets on AM need substantial memory, CPU time and disk space. Four-thread Word2Vec introduces run-to-run variation even with fixed seeds.

After full execution, aggregate the reproduced results:

```sh
python experiments/analyze_results.py --results runs/full \
  --tables runs/final-plan/main_training_tasks.tsv runs/final-plan/dimension_training_tasks.tsv \
  --output runs/reproduced-analysis
```

Here `runs/full` is the output root supplied to the full run. The analysis reports completeness, accuracy by condition and paired changes relative to the native Random baseline.
