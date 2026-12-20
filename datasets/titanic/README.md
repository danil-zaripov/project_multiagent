# Titanic

Seaborn Titanic passenger observations. The target survived is a binary indicator. 891 rows.

## Source and citation

Seaborn data repository, Titanic passenger table. [Upstream source](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv). Pinned [original bytes](../_sources/titanic.csv), SHA-256 `81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2`.

## License

The source repository gives no dataset-specific license for this CSV. Check applicable source terms before redistribution.

## Preparation

Keep only survived and a pre-embarkation predictor allowlist. Exclude alive, cabin deck and redundant recodings. Preserve original rows and blank cells.

Agent inputs are `data.csv` and `task.json`. The ground truth is reserved for evaluation.
