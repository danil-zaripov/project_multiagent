# UCI Bike Sharing

Daily Capital Bikeshare observations. cnt is the total daily rental count. UCI season codes are 1 spring, 2 summer, 3 fall, and 4 winter. 731 rows.

## Source and citation

Fanaee-T & Gama (2013). [Bike Sharing](https://doi.org/10.24432/C5W894). [Upstream source](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip). Pinned [original bytes](../_sources/bike-sharing.zip), SHA-256 `b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401`.

## License

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Preparation

Use day.csv from the official release. Retain all original fields and rows. This is a descriptive task. casual and registered are components of cnt and would leak the total in a prediction task.

Agent inputs are `data.csv` and `task.json`. The ground truth is reserved for evaluation.
