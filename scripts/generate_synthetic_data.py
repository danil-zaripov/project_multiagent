"""Generate reproducible retail data and its private injection manifest."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 987321


def generate():
    rng = np.random.default_rng(SEED)
    n = 1980
    dates = pd.Series(
        pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
    )
    groups = rng.choice(["Online", "Store", "Wholesale"], n)
    price = rng.uniform(8, 70, n).round(2)
    season = np.cos(2 * np.pi * (dates.dt.month.to_numpy() - 12) / 12)
    uplift = pd.Series(groups).map({"Online": 2, "Store": 0, "Wholesale": 5}).to_numpy()
    units = np.maximum(
        1, np.rint(9 + 3 * season + uplift + rng.normal(0, 1.6, n))
    ).astype(int)
    original = pd.DataFrame(
        {
            "date": dates.dt.strftime("%Y-%m-%d"),
            "channel": groups,
            "unit_price": price,
            "units": units,
            "sales": (price * units).round(2),
            "noise_numeric": rng.normal(size=n).round(6),
            "noise_category": rng.choice(["X", "Y", "Z"], n),
        }
    )
    observed = original.copy()
    missing, outliers, variants = np.split(rng.choice(n, 60, replace=False), [30, 35])
    observed.loc[missing, "unit_price"] = np.nan
    observed.loc[outliers, "sales"] *= 25
    labels = {"Online": " online ", "Store": "STORE", "Wholesale": "wholesale"}
    observed.loc[variants, "channel"] = observed.loc[variants, "channel"].map(labels)
    eligible = np.setdiff1d(np.arange(n), np.concatenate([missing, outliers, variants]))
    duplicate_indices = rng.choice(eligible, 20, replace=False)
    observed = pd.concat(
        [observed, observed.iloc[duplicate_indices]], ignore_index=True
    )
    return (
        original,
        observed,
        {
            "seed": SEED,
            "original_rows": n,
            "seasonal_units_amplitude": 3,
            "seasonal_peak_month": 12,
            "channel_unit_offsets": {"Online": 2, "Store": 0, "Wholesale": 5},
            "sales_formula": "unit_price * units, rounded to cents before anomalies",
            "unit_price_missing_rows": missing.tolist(),
            "sales_outlier_rows": outliers.tolist(),
            "sales_outlier_multiplier": 25,
            "inconsistent_channel_rows": variants.tolist(),
            "inconsistent_channel_labels": labels,
            "duplicate_source_rows": duplicate_indices.tolist(),
            "noise_features": ["noise_numeric", "noise_category"],
        },
    )


def write_synthetic(folder):
    folder.mkdir(parents=True, exist_ok=True)
    original, observed, manifest = generate()
    original.to_csv(folder / "original.csv", index=False, lineterminator="\n")
    observed.to_csv(folder / "data.csv", index=False, lineterminator="\n")
    (folder / "injections.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("datasets/retail"))
    write_synthetic(parser.parse_args().folder)
