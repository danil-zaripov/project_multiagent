# Synthetic retail sales

Simulated retail transactions. Sales and unit price are in simulated currency units. 2,000 rows.

## Source and citation

Generated for this benchmark with scripts/generate_synthetic_data.py. The pristine generated source is [original.csv](original.csv).

## License

[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) for the generated data.

## Preparation

Seed NumPy with 987321. Save the original simulation separately, then inject missing prices, inflated sales, label variants, and exact duplicate rows. Keep independent noise columns. The evaluator-only injection manifest uses zero-based original row indices.

Agent inputs are `data.csv` and `task.json`. The ground truth is reserved for evaluation.
