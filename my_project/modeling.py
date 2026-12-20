"""Fixed evaluation splits and fold-local preprocessing."""

import math

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 123789


def make_split(frame, target, task, time=None, entity=None):
    if time and entity:
        raise ValueError("Confirm either chronological or entity-based evaluation.")
    eligible = frame.loc[frame[target].notna()]
    if task == "regress":
        values = pd.to_numeric(eligible[target], errors="coerce")
        if values.isna().any() or not values.map(math.isfinite).all():
            raise ValueError("Regression requires a finite numeric target.")
    if len(eligible) < 8:
        raise ValueError("Too few rows with observed targets for evaluation.")
    rows = eligible.index.tolist()
    labels = eligible[target]
    if time:
        dates = pd.to_datetime(eligible[time], errors="coerce", utc=True)
        if dates.isna().any():
            raise ValueError(
                "Confirm valid timestamps before chronological evaluation."
            )
        dates = dates.sort_values()
        blocks = [part.index.tolist() for _, part in dates.groupby(dates)]
        cut = min(
            range(4, len(blocks)),
            key=lambda n: abs(sum(map(len, blocks[n:])) - len(rows) / 5),
            default=None,
        )
        if cut is None:
            raise ValueError(
                "Need five distinct timestamps for chronological evaluation."
            )
        train = sum(blocks[:cut], [])
        holdout = sum(blocks[cut:], [])
        edges = [0, cut // 4, cut // 2, 3 * cut // 4, cut]
        folds = [
            (sum(blocks[: edges[i]], []), sum(blocks[edges[i] : edges[i + 1]], []))
            for i in range(1, 4)
        ]
    elif entity:
        if eligible[entity].isna().any():
            raise ValueError("Entity keys are required for every eligible row.")
        groups = eligible[entity].drop_duplicates().tolist()
        if len(groups) < 4:
            raise ValueError("Need at least four distinct entities.")
        _, test_groups = train_test_split(groups, test_size=0.2, random_state=SEED)
        mask = eligible[entity].isin(test_groups)
        train, holdout = eligible.index[~mask].tolist(), eligible.index[mask].tolist()
        folds = index_folds(
            train, GroupKFold(3).split(train, groups=frame.loc[train, entity])
        )
    else:
        stratify = labels if task == "classify" else None
        try:
            train, holdout = train_test_split(
                rows, test_size=0.2, random_state=SEED, stratify=stratify
            )
        except ValueError:
            train, holdout = train_test_split(rows, test_size=0.2, random_state=SEED)
        train_labels = frame.loc[train, target]
        if task == "classify" and train_labels.value_counts().min() >= 3:
            folds = index_folds(
                train,
                StratifiedKFold(3, shuffle=True, random_state=SEED).split(
                    train, train_labels
                ),
            )
        else:
            folds = index_folds(
                train, KFold(3, shuffle=True, random_state=SEED).split(train)
            )
    if task == "classify":
        classes = set(labels)
        if len(classes) < 2 or any(
            set(frame.loc[fit, target]) != classes for fit, _ in folds
        ):
            raise ValueError(
                "Each classification fitting fold must contain every target class."
            )
    return {
        "train": list(map(int, train)),
        "holdout": list(map(int, holdout)),
        "folds": folds,
    }


def index_folds(rows, splits):
    return [
        ([int(rows[i]) for i in fit], [int(rows[i]) for i in validation])
        for fit, validation in splits
    ]


def score_models(frame, target, features, numeric, task, fit, test, models, *, fitted=None):
    classify = task == "classify"
    estimators = {
        "baseline": DummyClassifier(strategy="most_frequent")
        if classify
        else DummyRegressor(strategy="median"),
        "linear": LogisticRegression(max_iter=1000, random_state=SEED)
        if classify
        else Ridge(),
        "forest": (RandomForestClassifier if classify else RandomForestRegressor)(
            n_estimators=50, random_state=SEED, n_jobs=1
        ),
    }
    # Complete-case filters only remove rows within their original partition.
    fit = frame.index.intersection(fit)
    test = frame.index.intersection(test)
    fit_x = frame.loc[fit, features]
    test_x = frame.loc[test, features]
    fit_y, test_y = frame.loc[fit, target], frame.loc[test, target]
    if not classify:
        fit_y, test_y = fit_y.astype(float), test_y.astype(float)
    else:
        fit_y, test_y = fit_y.astype(str), test_y.astype(str)
    scores, failures = {}, {}
    for name in models:
        preprocessor = ColumnTransformer(
            [
                (
                    "numeric",
                    make_pipeline(
                        SimpleImputer(strategy="median", keep_empty_features=True),
                        StandardScaler(),
                    ),
                    [f for f in features if f in numeric],
                ),
                (
                    "categorical",
                    make_pipeline(
                        SimpleImputer(
                            strategy="most_frequent", keep_empty_features=True
                        ),
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    ),
                    [f for f in features if f not in numeric],
                ),
            ]
        )
        try:
            pipeline = make_pipeline(preprocessor, estimators[name])
            predicted = pipeline.fit(fit_x, fit_y).predict(test_x)
            scores[name] = float(
                f1_score(
                    test_y,
                    predicted,
                    labels=sorted(set(fit_y)),
                    average="macro",
                    zero_division=0,
                )
                if classify
                else mean_absolute_error(test_y, predicted)
            )
            if fitted is not None:
                fitted[name] = pipeline
        except (ValueError, TypeError) as exc:
            failures[name] = type(exc).__name__
    return scores, failures
