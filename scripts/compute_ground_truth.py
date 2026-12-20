"""Calculate the private reference findings directly from standardized CSVs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from my_project.modeling import make_split


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def compute(folder):
    task = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    data = folder / "data.csv"
    frame = pd.read_csv(data, keep_default_na=False, na_values=[""])
    quality = {
        "rows": len(frame),
        "columns": len(frame.columns),
        "missing_by_column": {k: int(v) for k, v in frame.isna().sum().items()},
        "duplicate_rows_after_first": int(frame.duplicated().sum()),
    }
    findings = {}

    def add(key, description, value, tolerance=0):
        findings[key] = {
            "description": description,
            "expected": value,
            "absolute_tolerance": tolerance,
        }

    def groups(group, measure, aggregation):
        return {
            str(k): float(v)
            for k, v in getattr(frame.groupby(group)[measure], aggregation)().items()
        }

    def numeric(series, aggregation):
        return float(getattr(frame[series], aggregation)())

    dataset = task["dataset_id"]
    if dataset == "titanic":
        add(
            "survival_rate",
            "Mean of the binary survival indicator.",
            numeric("survived", "mean"),
            0.005,
        )
        add("age_missing", "Blank age cells.", quality["missing_by_column"]["age"])
    elif dataset == "wine_quality":
        add(
            "alcohol_median",
            "Median alcohol percentage for red wine.",
            numeric("alcohol", "median"),
            0.005,
        )
        add(
            "alcohol_quality_correlation",
            "Pearson r between alcohol and quality.",
            float(frame.alcohol.corr(frame.quality)),
            0.005,
        )
        add(
            "duplicate_rows",
            "Exact duplicates after the first occurrence.",
            quality["duplicate_rows_after_first"],
        )
    elif dataset == "penguins":
        add(
            "species_counts",
            "Number of observations by species.",
            {k: int(v) for k, v in frame.species.value_counts().items()},
        )
        add(
            "species_body_mass_median",
            "Median observed body mass in grams by species.",
            groups("species", "body_mass_g", "median"),
            0.5,
        )
        add(
            "body_mass_missing",
            "Blank body mass cells.",
            quality["missing_by_column"]["body_mass_g"],
        )
    elif dataset == "bike_sharing":
        add(
            "average_daily_rentals",
            "Average daily total rentals by UCI season code.",
            groups("season", "cnt", "mean"),
            0.5,
        )
    elif dataset == "retail":
        add(
            "price_sales_correlation",
            "Pearson r on rows with observed price and sales.",
            float(frame.unit_price.corr(frame.sales)),
            0.005,
        )
        frame["normalized_channel"] = frame.channel.str.strip().str.title()
        add(
            "channel_median_units",
            "Median units by normalized channel, retaining all rows.",
            groups("normalized_channel", "units", "median"),
            0.005,
        )
        add(
            "duplicates",
            "Exact duplicates in the supplied CSV.",
            quality["duplicate_rows_after_first"],
        )
        add(
            "missing_price",
            "Blank unit price cells.",
            quality["missing_by_column"]["unit_price"],
        )
        q1, q3 = frame.sales.quantile([0.25, 0.75])
        add(
            "extreme_sales",
            "Sales observations above Q3 plus three times the IQR.",
            int(frame.sales.gt(q3 + 3 * (q3 - q1)).sum()),
        )
        add(
            "variant_labels",
            "Counts of noncanonical channel labels.",
            {
                str(k): int(v)
                for k, v in frame.loc[
                    frame.channel.ne(frame.normalized_channel), "channel"
                ]
                .value_counts()
                .items()
            },
        )
    else:
        raise ValueError(f"Unknown dataset {dataset}")

    if task["date_column"]:
        dates = pd.to_datetime(
            frame[task["date_column"]], format="%Y-%m-%d", errors="raise"
        )
        month = dates.dt.to_period("M")
        measure = "cnt" if dataset == "bike_sharing" else "sales"
        monthly = frame[measure].groupby(month).sum(min_count=1)
        add(
            "monthly_totals",
            "Total recorded value per observed calendar month, retaining all rows.",
            {str(k): float(v) for k, v in monthly.items()},
            0.05,
        )
        add(
            "missing_months",
            "Absent calendar months within the observed period.",
            [
                str(k)
                for k in pd.period_range(month.min(), month.max(), freq="M").difference(
                    monthly.index
                )
            ],
        )
    truth = {
        "dataset_id": dataset,
        "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "quality": quality,
        "findings": findings,
        "evaluation": {
            "scoring": "One point per matching evidence-backed finding, divided by number of findings.",
            "numeric_tolerance": "Absolute tolerance applies per numeric value. Count values match exactly.",
            "prediction_check": (
                "Confirm leakage exclusion, fixed folds and baseline comparison."
                if task["target_column"]
                else None
            ),
        },
    }
    if task["target_column"]:
        # Share only the fixed split policy. Calculate statistics independently of analysis tools.
        split_input = pd.read_csv(
            data, dtype=str, keep_default_na=False, na_values=[""]
        )
        split = make_split(
            split_input,
            task["target_column"],
            task["task_type"],
            task["date_column"],
            task.get("entity_column"),
        )
        training = frame.loc[split["train"]]
        values = (
            {
                "survival_rate": float(training.survived.mean()),
                "age_missing": int(training.age.isna().sum()),
            }
            if dataset == "titanic"
            else {
                "alcohol_median": float(training.alcohol.median()),
                "alcohol_quality_correlation": float(
                    training.alcohol.corr(training.quality)
                ),
                "duplicate_rows": int(training.duplicated().sum()),
            }
        )
        truth["training_reference"] = {
            "rows": len(training),
            "holdout_rows": len(split["holdout"]),
            "split_sha256": hashlib.sha256(
                json.dumps(split, sort_keys=True).encode()
            ).hexdigest(),
            "findings": {
                key: {**findings[key], "expected": value}
                for key, value in values.items()
            },
        }
    if dataset == "retail":
        manifest = json.loads((folder / "injections.json").read_text(encoding="utf-8"))
        original = pd.read_csv(folder / "original.csv")
        rows = manifest["sales_outlier_rows"]
        measured = (
            frame.iloc[rows].sales.to_numpy() / original.iloc[rows].sales.to_numpy()
        )
        truth["injected_properties"] = manifest
        truth["measured_properties"] = {
            "sales_outlier_ratios": measured.round(10).tolist(),
            "observed_sales_above_upper_3iqr_fence": findings["extreme_sales"][
                "expected"
            ],
            "units_mean_by_calendar_month": {
                str(k): float(v)
                for k, v in frame.units.groupby(dates.dt.month).mean().items()
            },
            "noise_numeric_sales_pearson": float(frame.noise_numeric.corr(frame.sales)),
            "units_median_by_noise_category": groups(
                "noise_category", "units", "median"
            ),
            "variant_label_counts": findings["variant_labels"]["expected"],
            "group_medians": findings["channel_median_units"]["expected"],
            "price_sales_pearson": findings["price_sales_correlation"]["expected"],
        }
        if (
            quality["rows"] != 2000
            or quality["duplicate_rows_after_first"]
            != len(manifest["duplicate_source_rows"])
            or quality["missing_by_column"]["unit_price"]
            != len(manifest["unit_price_missing_rows"])
            or sum(truth["measured_properties"]["variant_label_counts"].values())
            != len(manifest["inconsistent_channel_rows"])
            or not all(
                abs(v - manifest["sales_outlier_multiplier"]) < 1e-8 for v in measured
            )
        ):
            raise ValueError("Synthetic injections do not match measured data.")
    write_json(folder / "ground_truth.json", truth)
    return truth


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for folder in parser.parse_args().folders:
        compute(folder)
