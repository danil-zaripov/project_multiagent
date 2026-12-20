# UCI Wine Quality · red

Physicochemical measurements and a sensory quality score for Portuguese red vinho verde. 1,599 rows.

## Source and citation

Cortez, Cerdeira, Almeida, Matos & Reis (2009). [Wine Quality](https://doi.org/10.24432/C56S3T). [Upstream source](https://archive.ics.uci.edu/static/public/186/wine+quality.zip). Pinned [original bytes](../_sources/wine-quality.zip), SHA-256 `3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4`.

## License

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Preparation

Read winequality-red.csv as semicolon-delimited and emit comma-delimited CSV. Group identical numerical predictor tuples using a stable key that never uses quality. Keep every original observation.

Agent inputs are `data.csv` and `task.json`. The ground truth is reserved for evaluation.
