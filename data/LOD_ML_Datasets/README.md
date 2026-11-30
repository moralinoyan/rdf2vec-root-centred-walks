# SW4ML external validation data

The [University of Mannheim SW4ML benchmark](https://data.dws.informatik.uni-mannheim.de/rmlod/LOD_ML_Datasets/data/datasets/RDF_Datasets/) hosts the RDF graphs and fixed training and test splits for AIFB, MUTAG, BGS and AM. The [source manifest](sources.csv) gives the exact inputs with their local paths and SHA-256 checksums. BGS uses the lithogenesis split. AM uses its data, people and thesaurus graphs.

From the repository root, run:

```sh
python final_experiments/download_external.py
python 1experiments/scripts/prepare_external_datasets.py
```

Preparation writes graphs with the following predicates removed, normalized splits, hashes and coverage audits under each dataset’s `prepared/` directory.

| Dataset | Excluded predicates |
| --- | --- |
| AIFB | `swrc:affiliation`, `swrc:employs` |
| AM | `am:objectCategory`, `am:material` |
| BGS | `bgs:hasLithogenesis`, `bgs:hasLithogenesisDescription` |
| MUTAG | `carcinogenesis:isMutagenic` |

BGS removes the lithogenesis description as an additional proxy for the target.
