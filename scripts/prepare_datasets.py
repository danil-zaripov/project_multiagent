"""Prepare and validate the benchmark. Run with python -m scripts.prepare_datasets."""

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from framework import ScenarioSpec
from my_project.env import ProjectEnv
from scripts.compute_ground_truth import compute, write_json
from scripts.generate_synthetic_data import write_synthetic

ROOT = Path(__file__).resolve().parents[1]
SEABORN = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
WINE = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
PENGUINS = "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv"
BIKE = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"

SOURCES = {
    "titanic": (
        "titanic.csv",
        SEABORN,
        "81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2",
    ),
    "wine_quality": (
        "wine-quality.zip",
        WINE,
        "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4",
    ),
    "penguins": (
        "penguins.csv",
        PENGUINS,
        "f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93",
    ),
    "bike_sharing": (
        "bike-sharing.zip",
        BIKE,
        "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
    ),
}
WINE_FEATURES = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]
TASKS = {
    "titanic": {
        "context": "Seaborn Titanic passenger observations. The target survived is a binary indicator.",
        "objective": "Quantify age missingness and overall survival, then predict survival using embarkation-time fields.",
        "task_type": "classify",
        "target_column": "survived",
        "features": ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"],
    },
    "wine_quality": {
        "context": "Physicochemical measurements and a sensory quality score for Portuguese red vinho verde.",
        "objective": "Report median alcohol, its Pearson correlation with quality, and exact duplicates. Predict quality from physicochemical measurements.",
        "task_type": "regress",
        "target_column": "quality",
        "features": WINE_FEATURES,
        "entity_column": "predictor_group",
        "units": {"alcohol": "% volume"},
    },
    "penguins": {
        "context": "Adult penguin measurements and species from the Palmer Archipelago.",
        "objective": "Report species counts, median body mass by species, and body-mass missingness.",
        "task_type": "explore",
        "units": {"body_mass_g": "g"},
    },
    "bike_sharing": {
        "context": "Daily Capital Bikeshare observations. cnt is the total daily rental count. UCI season codes are 1 spring, 2 summer, 3 fall, and 4 winter.",
        "objective": "Compare average daily rentals by season, monthly rental totals, and calendar coverage.",
        "task_type": "explore",
        "date_column": "dteday",
        "units": {"cnt": "rentals"},
    },
    "retail": {
        "context": "Simulated retail transactions. Sales and unit price are in simulated currency units.",
        "objective": "Quantify quality defects and label inconsistencies, compare median units by normalized channel, and measure price–sales correlation and monthly total sales with coverage.",
        "task_type": "explore",
        "date_column": "date",
        "units": {"unit_price": "currency", "sales": "currency"},
    },
}
DOCUMENTATION = {
    "titanic": (
        "Titanic",
        "Seaborn data repository, Titanic passenger table.",
        "The source repository gives no dataset-specific license for this CSV. Check applicable source terms before redistribution.",
        "Keep only survived and a pre-embarkation predictor allowlist. Exclude alive, cabin deck and redundant recodings. Preserve original rows and blank cells.",
    ),
    "wine_quality": (
        "UCI Wine Quality · red",
        "Cortez, Cerdeira, Almeida, Matos & Reis (2009). [Wine Quality](https://doi.org/10.24432/C56S3T).",
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).",
        "Read winequality-red.csv as semicolon-delimited and emit comma-delimited CSV. Group identical numerical predictor tuples using a stable key that never uses quality. Keep every original observation.",
    ),
    "penguins": (
        "Palmer Penguins",
        "Horst, Hill & Gorman (2020). [palmerpenguins](https://doi.org/10.5281/zenodo.3960218).",
        "[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).",
        "Use the package’s simplified penguins.csv, including observation year. Represent package NA markers as blank cells and retain their missingness.",
    ),
    "bike_sharing": (
        "UCI Bike Sharing",
        "Fanaee-T & Gama (2013). [Bike Sharing](https://doi.org/10.24432/C5W894).",
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).",
        "Use day.csv from the official release. Retain all original fields and rows. This is a descriptive task. casual and registered are components of cnt and would leak the total in a prediction task.",
    ),
    "retail": (
        "Synthetic retail sales",
        "Generated for this benchmark with scripts/generate_synthetic_data.py.",
        "[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) for the generated data.",
        "Seed NumPy with 42. Save the original simulation separately, then inject missing prices, inflated sales, label variants, and exact duplicate rows. Keep independent noise columns. The evaluator-only injection manifest uses zero-based original row indices.",
    ),
}


def source_file(root, dataset, offline):
    name, url, expected = SOURCES[dataset]
    path = root / "_sources" / name
    if not path.exists():
        if offline:
            raise FileNotFoundError(f"Missing pinned source {path}")
        with urlopen(url, timeout=30) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(
                f"{dataset}: downloaded source hash differs from pinned release"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{dataset}: cached source hash differs from pinned release")
    return path


def prepare_public(path, folder, dataset, task):
    member = {"wine_quality": "winequality-red.csv", "bike_sharing": "day.csv"}.get(
        dataset
    )
    if member:
        with ZipFile(path) as archive:
            raw = archive.read(member)
    else:
        raw = path.read_bytes()
    reader = csv.DictReader(
        io.StringIO(raw.decode("utf-8-sig"), newline=""),
        delimiter=";" if dataset == "wine_quality" else ",",
    )
    columns = list(reader.fieldnames)
    rows = list(reader)
    if dataset == "titanic":
        columns = ["survived", *task["features"]]
    elif dataset == "wine_quality":
        columns.append("predictor_group")
        for row in rows:
            signature = [float(row[key]).hex() for key in task["features"]]
            row["predictor_group"] = (
                "g_" + hashlib.sha256(json.dumps(signature).encode()).hexdigest()
            )
    elif dataset == "penguins":
        rows = [
            {key: value if value != "NA" else "" for key, value in row.items()}
            for row in rows
        ]
    with (folder / "data.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output, columns, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def load_scenario(folder):
    """Build the public runner input from exactly two files, without evaluator metadata."""
    task = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    config = {
        "csv": (folder / "data.csv").read_text(encoding="utf-8"),
        "target": task["target_column"],
        "time": task["date_column"],
        "entity": task.get("entity_column"),
        "features": task.get("features", []),
        "units": task.get("units", {}),
    }
    return ScenarioSpec(
        task["dataset_id"],
        task["dataset_id"],
        task["task_type"],
        task["context"] + " " + task["objective"],
        config,
        task["objective"],
    )


def validate(folder, rows_expected):
    scenario = load_scenario(folder)
    env = ProjectEnv()
    state = env.reset(scenario)
    if state["input_error"] or state["model_error"]:
        raise ValueError(state["input_error"] or state["model_error"])
    if len(env.frame) != rows_expected:
        raise ValueError(f"{folder.name}: unexpected row count")
    if env.target:
        if (
            env.eligible_features() != set(scenario.initial_state["features"])
            or env.target in env.eligible_features()
        ):
            raise ValueError(f"{folder.name}: invalid feature allowlist")
        fit, test = env.split["train"], env.split["holdout"]
        if set(fit) & set(test):
            raise ValueError(f"{folder.name}: overlapping holdout rows")
        entity = env.config.get("entity")
        if entity:
            for a, b in [(fit, test), *env.split["folds"]]:
                if set(env.frame.loc[a, entity]) & set(env.frame.loc[b, entity]):
                    raise ValueError(
                        f"{folder.name}: repeated predictor groups straddle splits"
                    )
    if env.config.get("time"):
        pd.to_datetime(env.frame[env.config["time"]], format="%Y-%m-%d", errors="raise")
    return env


def prepare(root, docs, *, offline=False):
    summaries = []
    counts = dict(zip(TASKS, [891, 1599, 344, 731, 2000], strict=True))
    for dataset, definition in TASKS.items():
        folder = root / dataset
        folder.mkdir(parents=True, exist_ok=True)
        task = {
            "dataset_id": dataset,
            "target_column": None,
            "date_column": None,
            **definition,
        }
        write_json(folder / "task.json", task)
        if dataset == "retail":
            write_synthetic(folder)
            provenance = (
                "The pristine generated source is [original.csv](original.csv)."
            )
        else:
            source = source_file(root, dataset, offline)
            provenance = (
                f"[Upstream source]({SOURCES[dataset][1]}). "
                f"Pinned [original bytes](../_sources/{source.name}), SHA-256 `{SOURCES[dataset][2]}`."
            )
            prepare_public(source, folder, dataset, task)
        env = validate(folder, counts[dataset])
        truth = compute(folder)
        if (
            env.split
            and truth["training_reference"]["split_sha256"] != env.state["split_id"]
        ):
            raise ValueError(f"{dataset}: evaluator and runner splits differ")
        title, citation, license_text, methodology = DOCUMENTATION[dataset]
        (folder / "README.md").write_text(
            f"# {title}\n\n{task['context']} {truth['quality']['rows']:,} rows.\n\n"
            f"## Source and citation\n\n{citation} {provenance}\n\n"
            f"## License\n\n{license_text}\n\n## Preparation\n\n{methodology}\n\n"
            "Agent inputs are `data.csv` and `task.json`. The ground truth is reserved for evaluation.\n",
            encoding="utf-8",
        )
        summaries.append((dataset, title, env.state["task"], truth))
    write_summary(docs, summaries)


def write_summary(path, summaries):
    lines = [
        "# Benchmark datasets",
        "",
        "## Reproduction",
        "",
        "Run `python -m scripts.prepare_datasets --offline` from the repository root. "
        "Omit `--offline` to fetch missing sources. Source hashes are checked before use.",
        f"The recorded environment uses NumPy {np.__version__} and pandas {pd.__version__}.",
        "",
        "## Datasets",
        "",
        "| Dataset | Rows | Task | Required findings |",
        "| --- | ---: | --- | --- |",
    ]
    for dataset, title, task, truth in summaries:
        descriptions = " ".join(
            item["description"] for item in truth["findings"].values()
        )
        lines.append(
            f"| [{title}](../datasets/{dataset}/README.md) | {truth['quality']['rows']:,} | {task} | {descriptions} |"
        )
    lines.extend(
        [
            "",
            "## Expected anchors",
            "",
            *[
                f"- **{title}** "
                + next(
                    f"{item['description']} {json.dumps(item['expected'], sort_keys=True)}."
                    for item in truth["findings"].values()
                    if not isinstance(item["expected"], (list, dict))
                )
                for dataset, title, _, truth in summaries
                if dataset != "bike_sharing"
            ],
            "- **UCI Bike Sharing** "
            + ", ".join(
                f"season {key} averaged {value:.1f} rentals/day"
                for key, value in summaries[3][3]["findings"]["average_daily_rentals"][
                    "expected"
                ].items()
            )
            + ".",
            "",
            "## Evaluation",
            "",
            "Supply the same ScenarioSpec from `scripts.prepare_datasets.load_scenario` to each runner. "
            "The loader reads only the task and data. Keep evaluator files and this summary out of model context.",
            "",
            "Score reports offline against ground_truth.json. Each required finding earns one point when "
            "its value matches the declared absolute tolerance and it cites valid evidence. "
            "Check each value of grouped and monthly findings, including denominators and missingness. "
            "Score missing or unsupported findings zero. Divide by the number of findings. "
            "Score incomplete attempts and report paired differences.",
            "",
            "For prediction, separately check allowlists, holdout sealing, and the fold-local baseline "
            "comparison. Use macro F1 for Titanic and MAE for wine. For descriptive findings on those tasks, "
            "score against training_reference in ground_truth.json. The whole-dataset findings document "
            "the source population. Exploratory tasks score against the complete benchmark data.",
            "",
            "Use equal model settings, resource limits, and repeat counts for the two architectures. "
            "The benchmark preparation does not execute either architecture or call an LLM.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "datasets")
    parser.add_argument(
        "--summary", type=Path, default=ROOT / "docs" / "benchmark_datasets.md"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use verified local source snapshots only.",
    )
    args = parser.parse_args()
    prepare(args.root, args.summary, offline=args.offline)
