# Benchmark datasets

## Reproduction

Run `python -m scripts.prepare_datasets --offline` from the repository root. Omit `--offline` to fetch missing sources. Source hashes are checked before use.
The recorded environment uses NumPy 2.5.5 and pandas 3.1.2.

## Datasets

| Dataset | Rows | Task | Required findings |
| --- | ---: | --- | --- |
| [Titanic](../datasets/titanic/README.md) | 891 | classify | Mean of the binary survival indicator. Blank age cells. |
| [UCI Wine Quality · red](../datasets/wine_quality/README.md) | 1,599 | regress | Median alcohol percentage for red wine. Pearson r between alcohol and quality. Exact duplicates after the first occurrence. |
| [Palmer Penguins](../datasets/penguins/README.md) | 344 | explore | Number of observations by species. Median observed body mass in grams by species. Blank body mass cells. |
| [UCI Bike Sharing](../datasets/bike_sharing/README.md) | 731 | explore | Average daily total rentals by UCI season code. Total recorded value per observed calendar month, retaining all rows. Absent calendar months within the observed period. |
| [Synthetic retail sales](../datasets/retail/README.md) | 2,000 | explore | Pearson r on rows with observed price and sales. Median units by normalized channel, retaining all rows. Exact duplicates in the supplied CSV. Blank unit price cells. Sales observations above Q3 plus three times the IQR. Counts of noncanonical channel labels. Total recorded value per observed calendar month, retaining all rows. Absent calendar months within the observed period. |

## Expected anchors

- **Titanic** Mean of the binary survival indicator. 0.3838383838383838.
- **UCI Wine Quality · red** Median alcohol percentage for red wine. 10.2.
- **Palmer Penguins** Blank body mass cells. 2.
- **Synthetic retail sales** Pearson r on rows with observed price and sales. 0.34955343282884516.
- **UCI Bike Sharing** season 1 averaged 2604.1 rentals/day, season 2 averaged 4992.3 rentals/day, season 3 averaged 5644.3 rentals/day, season 4 averaged 4728.2 rentals/day.

## Evaluation

Supply the same ScenarioSpec from `scripts.prepare_datasets.load_scenario` to each runner. The loader reads only the task and data. Keep evaluator files and this summary out of model context.

Score reports offline against ground_truth.json. Each required finding earns one point when its value matches the declared absolute tolerance and it cites valid evidence. Check each value of grouped and monthly findings, including denominators and missingness. Score missing or unsupported findings zero. Divide by the number of findings. Score incomplete attempts and report paired differences.

For prediction, separately check allowlists, holdout sealing, and the fold-local baseline comparison. Use macro F1 for Titanic and MAE for wine. For descriptive findings on those tasks, score against training_reference in ground_truth.json. The whole-dataset findings document the source population. Exploratory tasks score against the complete benchmark data.

Use equal model settings, resource limits, and repeat counts for the two architectures. The benchmark preparation does not execute either architecture or call an LLM.
