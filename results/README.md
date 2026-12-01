# Final experiment results

This export contains all 13,688 measured training runs and all 4,200 extraction records. The main study has 8,120 training runs with five seeds per configuration and corpus condition. The dimension ablation adds 5,568 training runs.

An earlier export incorrectly tagged ten measured AM training runs at budget 1,000 as synthetic and labelled the export as a demo. The experiment author confirmed that this was a logging error. The correction changes the status fields only. Task IDs, seeds, accuracies and timings are preserved.

## Files and units

| File | Contents |
| --- | --- |
| `run_metrics.csv` | One row per training. Joins the corrected seed export with extraction statistics and the available post-matching corpus sizes. |
| `raw_seed_results.csv` | Corrected seed-level accuracy, Word2Vec and classification timing, and stable training task IDs. |
| `corpus-statistics.csv` | One row per extraction, with corpus sizes, extraction runtime and corpus hashes. |
| `accuracy_summary.csv` | Accuracy aggregated over seeds. |
| `paired_summary.csv` | Paired accuracy deltas against Random and seed-bootstrap intervals. |
| `completeness.json` | Training run counts for the final export. |

- `accuracy` is a fraction. `extraction_seconds`, `training_seconds` and `classifier_seconds` are wall-clock seconds. Word2Vec timing includes vocabulary construction. Extraction timing includes graph loading, walk generation and serialization. Extraction time is shared when multiple conditions or dimensions reuse a corpus.
- `corpus_mode=native` uses the extracted corpus as-is. `random_matched` caps tokens at the paired Random corpus. Random is trained once and serves as the baseline for both conditions.
- `native_tokens` and `native_sentences` describe the extracted corpus. `training_tokens` and `training_sentences` describe the corpus consumed by Word2Vec. The study author recovered and supplied the counts in `recovered-matching.csv` for four token-limited AM runs at budget 1,000. For the remaining Community run (seed 45, task `4eecd15b1c97ff09`), both fields are blank. Its extraction size, times and accuracy remain available. The `training_token_limit` column gives the paired Random corpus size for each token-limited run. It is an upper bound on the actual training token count.
- `synthetic=0` marks measured runs. DLCC graphs are synthetic benchmark inputs on which real extraction and training runs were performed.

The summaries in this repository were regenerated from the complete corrected seed export, including the seeded bootstrap intervals. The per-run measurements are unchanged. Floating-point standard deviations may differ in the last digit across Python versions.
