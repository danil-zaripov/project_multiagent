"""Structured, auditable operations available to the analysis workflows."""

from statistics import mean, pstdev
from typing import Literal

import pandas as pd
from pydantic import AliasChoices, BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema

from framework import DANGEROUS, READ, WRITE, Registry
from framework.tools import ToolInputError

from .modeling import SEED, score_models

Stage = Literal["plan", "prepare", "analysis", "model", "lead", "review"]

STAGE_TOOLS = {
    "plan": {"set_plan"},
    "prepare": {"inspect_quality", "prepare_data"},
    "analysis": {"summarize", "compare_groups", "time_summary", "plot"},
    "model": {"validate_features", "run_experiment"},
    "lead": {"write_report"},
    "review": {"check_report", "check_method", "submit_review"},
}
VISIBLE = {
    "plan": set(),
    "prepare": {"plan", "quality", "view"},
    "analysis": {"plan", "quality", "view", "summary", "compare_groups", "time_summary", "plot"},
    "model": {"plan", "quality", "view", "features", "experiment"},
    "lead": {"plan", "quality", "view", "summary", "compare_groups", "time_summary", "plot", "experiment", "draft"},
    "review": {"plan", "quality", "view", "summary", "compare_groups", "time_summary", "plot", "experiment", "draft"},
}


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Mutation(Args):
    idempotency_key: str = Field(min_length=1, max_length=100)


class Evidence(Args):
    ids: list[str] = Field(min_length=1, max_length=8)


class Plan(Mutation):
    columns: list[str] = Field(min_length=1, max_length=50)
    criteria: str = Field(min_length=1, max_length=1500,
                          description="Concise analytical plan, preferably under 800 characters.")


class Prepare(Mutation):
    types: dict[str, Literal["number", "category"]] = Field(default_factory=dict)
    missing: dict[str, list[str]] = Field(default_factory=dict)
    keep_complete: list[str] | None = None


class Summary(Mutation):
    column: str
    other: str | None = None
    slot: str = Field(default="summary", pattern=r"^[a-z][a-z0-9_]{0,40}$")


class Group(Summary):
    group: str
    aggregation: Literal["mean", "median", "sum"] = "median"


class Compare(Group):
    aggregation: Literal["mean", "median", "sum", "proportion"] = "median"
    category: str | None = Field(default=None, description="Category counted for a proportion, such as '1'.")


class Time(Group):
    group: str = ""
    aggregation: Literal["mean", "median", "sum"] = "sum"
    interval: Literal["D", "M", "Q", "Y"] = "M"


class Plot(Mutation):
    source: str
    kind: Literal["histogram", "bar", "box", "scatter", "line"]
    title: str = Field(min_length=1, max_length=120)
    slot: str = Field(default="chart", pattern=r"^[a-z][a-z0-9_]{0,40}$")
    fill_gaps: bool = False


class Features(Mutation):
    columns: list[str] = Field(min_length=1, max_length=50)


class Experiment(Mutation):
    features_id: str


class ValueRef(Args):
    artifact_id: str
    path: list[str | int] = Field(min_length=1, max_length=5,
                                  description="String dictionary keys or zero-based array indices.")
    unit: str | None = None


class Claim(Args):
    claim_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,30}$")
    text: str = Field(min_length=1, max_length=500)
    values: dict[str, ValueRef]
    evidence_ids: list[str] = Field(min_length=1, max_length=8)
    chart_id: str | None = None


class Recommendation(Args):
    action: str = Field(min_length=1, max_length=500)
    basis: str = Field(min_length=1, max_length=500)


class DraftContent(Args):
    population: str = Field(min_length=1, max_length=600)
    quality: str = Field(min_length=1, max_length=600)
    methods: str = Field(min_length=1, max_length=600)
    claims: list[Claim] = Field(min_length=1, max_length=10)
    charts: list[str] = Field(default_factory=list, max_length=3)
    # Accept legacy batches. The runner derives the stored link.
    experiment_ids: SkipJsonSchema[list[str]] = Field(default_factory=list, max_length=1)
    limitations: str = Field(min_length=1, max_length=1000)
    recommendations: list[Recommendation] = Field(min_length=1, max_length=4)


class Draft(Mutation, DraftContent):
    pass


class Issue(Args):
    id: str
    severity: Literal["blocking", "warning"]
    owner: Literal["prepare", "analysis", "model", "lead"]
    evidence_ids: list[str] = Field(default_factory=list, max_length=8)
    problem: str = Field(min_length=1, max_length=800)
    requested_change: str = Field(min_length=1, max_length=800,
                                  validation_alias=AliasChoices("requested_change", "request_change"))
    acceptance_check: str = Field(min_length=1, max_length=800)


class ReviewDecision(Args):
    draft_version: int = Field(ge=1)
    decision: Literal["approve", "revise"]
    issues: list[Issue] = Field(default_factory=list, max_length=8)
    resolved: list[str] = Field(default_factory=list, max_length=16)


class Review(Mutation, ReviewDecision):
    pass


class Release(Mutation):
    draft_version: int = Field(ge=1)


def approve_action(tool, args, ctx):
    env = ctx.env
    state = env.state
    approved = (tool.name == "release_holdout" and env.release_authorized and env.split is not None
                and state["status"] == "approved" and state["reviews"]
                and state["reviews"][-1]["decision"] == "approve"
                and args.draft_version == state["draft_version"] and not env.checks())
    return bool(approved), "Holdout access requires finalization of the current approved draft."


def build_registry():
    registry = Registry()

    @registry.tool("read_evidence", "Read current evidence allowed for this stage.", Evidence)
    def read_evidence(ctx, args):
        return {key: ctx.env.current(key)["payload"] for key in args.ids
                if ctx.env.current(key)["stat"] in VISIBLE[ctx.env.stage]}

    @registry.tool("set_plan", "Record relevant columns and success criteria.", Plan, WRITE, "planning")
    def set_plan(ctx, args):
        env = ctx.env
        if not set(args.columns) <= set(env.state["schema"]):
            raise ToolInputError("Use only column names listed in the dataset schema.")
        return env.put("plan", "plan", {"columns": args.columns, "criteria": args.criteria})

    @registry.tool("inspect_quality", "Profile the current working data.", Args, READ, "preparation")
    def inspect_quality(ctx, args):
        return ctx.env.quality()

    @registry.tool("prepare_data", "Declare conversions, missing markers, and explicit complete-case filters.",
                   Prepare, WRITE, "preparation")
    def prepare_data(ctx, args):
        env = ctx.env
        if "view" in env.state["active"]:
            raise ValueError("Only one working view is allowed per stage.")
        cleaning = args.model_dump(exclude={"idempotency_key"})
        if env.config.get("keep_complete"):
            cleaning["keep_complete"] = env.config["keep_complete"]
        view = env.prepare(**cleaning)
        env.cleaning = cleaning
        env.put("quality", "quality", env.quality())
        return env.put("view", "view", view)

    @registry.tool("summarize", "Compute distribution, frequencies, or paired correlation.", Summary, WRITE, "analysis")
    def summarize(ctx, args):
        return analyze(ctx.env, args, "summary")

    @registry.tool("compare_groups", "Summarize a numeric measure or a category's share within each group.",
                   Compare, WRITE, "analysis")
    def compare_groups(ctx, args):
        return analyze(ctx.env, args, "compare_groups")

    @registry.tool("time_summary", "Aggregate dated observations and preserve calendar gaps.", Time, WRITE, "analysis")
    def time_summary(ctx, args):
        return analyze(ctx.env, args, "time_summary")

    @registry.tool("plot", "Create a chart specification backed by a current table.", Plot, WRITE, "analysis")
    def plot(ctx, args):
        env = ctx.env
        source = env.state["active"].get(f"analysis_{args.source}", args.source)
        item = env.current(source)
        table = item["payload"]
        chart_types = {"summary": {"bar", "histogram", "scatter"}, "compare_groups": {"bar", "box"},
                       "time_summary": {"line"}}
        if args.kind not in chart_types.get(item["stat"], set()):
            raise ToolInputError("Chart type is incompatible with its source table.")
        values = table["values"]
        if args.kind == "histogram" and "histogram" not in table:
            raise ToolInputError("Histogram requires a numeric summary with bins.")
        if args.kind == "scatter" and "pairs" not in table:
            raise ToolInputError("Scatter requires a summary of two numeric columns.")
        if args.kind == "bar" and item["stat"] == "summary" and "proportions" not in table:
            raise ToolInputError("Frequency bars require a categorical summary.")
        if args.kind == "box" and not table.get("quartiles"):
            raise ToolInputError("Box plots require observed numeric values within groups.")
        chart = {"title": args.title, "kind": args.kind, "source": args.source,
                 "x": table.get("time") or table.get("group") or table.get("other") or table["column"],
                 "y": ("Count" if args.kind == "histogram" or "proportions" in table else
                       f"{table['column']} ({table['unit']})"),
                 "aggregation": table.get("aggregation"),
                 "preserves_gaps": not (args.fill_gaps and any(x is None for x in values.values()))}
        chart["source"] = source
        return put_analysis(env, args, "plot", chart, [source])

    @registry.tool("validate_features", "Accept only predictors confirmed available at prediction time.",
                   Features, WRITE, "modeling")
    def validate_features(ctx, args):
        env = ctx.env
        accepted = sorted(set(args.columns) & env.eligible_features())
        rejected = {key: "Unavailable, excluded, or reserved field" for key in sorted(set(args.columns) - set(accepted))}
        return env.put("features", "features", {"accepted": accepted, "rejected": rejected},
                       [env.state["active"]["view"]])

    @registry.tool("run_experiment", "Compare baseline, linear model, and forest on fixed training folds.",
                   Experiment, WRITE, "modeling")
    def run_experiment(ctx, args):
        env = ctx.env
        entry = env.current(args.features_id)
        if entry["stat"] != "features" or not env.split or not entry["payload"]["accepted"]:
            raise ToolInputError("Select one or more eligible predictors with validate_features.")
        features = entry["payload"]["accepted"]
        names = ["baseline", "linear", "forest"]
        results = {name: [] for name in names}
        failures = {}
        for i, (fit, test) in enumerate(env.split["folds"], 1):
            scores, errors = score_models(env.view, env.target, features, env.numeric, env.task, fit, test, names)
            for name in names:
                results[name].append(scores.get(name))
            failures.update({f"{name}.fold{i}": error for name, error in errors.items()})
        means = {name: mean(scores) for name, scores in results.items() if None not in scores}
        if "baseline" not in means:
            raise ValueError("Baseline failed on a mandatory fold.")
        direction = -1 if env.task == "classify" else 1
        winner = min(means, key=lambda name: (direction * means[name], names.index(name)))
        payload = {"features": features, "metric": "macro_f1" if env.task == "classify" else "mae",
                   "fold_scores": results, "means": means, "spread": {n: pstdev(results[n]) for n in means},
                   "winner": winner, "failures": failures, "split_id": env.state["split_id"],
                   "fold_count": len(env.split["folds"]),
                   "baseline_strategy": "most_frequent" if env.task == "classify" else "median",
                   "entity_column": env.config.get("entity"),
                   "parameters": {"seed": SEED, "forest_estimators": 50, "logistic_max_iter": 1000}}
        return env.put("experiment", "experiment", payload, [args.features_id])

    @registry.tool("write_report", "Write an evidence-referenced draft.", Draft, WRITE, "reporting")
    def write_report(ctx, args):
        env = ctx.env
        payload = args.model_dump(exclude={"idempotency_key", "experiment_ids"})
        if len({claim.claim_id for claim in args.claims}) != len(args.claims):
            raise ToolInputError("Claim identifiers must be unique.")
        payload["experiment_ids"] = []
        experiment_id = env.state["active"].get("experiment")
        if env.target and env.split and experiment_id:
            try:
                if env.current(experiment_id)["stat"] == "experiment":
                    payload["experiment_ids"] = [experiment_id]
            except ToolInputError:
                pass
        refs = set(payload["charts"] + payload["experiment_ids"])
        for claim in args.claims:
            refs.update(claim.evidence_ids)
            if claim.chart_id:
                refs.add(claim.chart_id)
        # Keep a bad draft reviewable. The automated checks block approval.
        return env.put("draft", "draft", payload, parameters={"references": sorted(refs)})

    @registry.tool("check_report", "Check report evidence and charts.", Args, READ, "reviewing")
    def check_report(ctx, args):
        return [item for item in ctx.env.checks() if item["owner"] != "model"]

    @registry.tool("check_method", "Check split integrity and required model comparison.", Args, READ, "reviewing")
    def check_method(ctx, args):
        env = ctx.env
        return {"split_id": env.split_digest(), "issues": [i for i in env.checks() if i["owner"] == "model"]}

    @registry.tool("submit_review", "Record approval or actionable issues against the current draft.",
                   Review, WRITE, "reviewing")
    def submit_review(ctx, args):
        env = ctx.env
        if not env.state["draft_version"] or args.draft_version != env.state["draft_version"]:
            raise ToolInputError(f"Review must target draft_version {env.state['draft_version']}.")
        if env.state["reviews"] and env.state["reviews"][-1]["round"] == env.state["round"]:
            raise ToolInputError("Only one review per round.")
        previous = {item["id"]: item for item in env.state["issues"]}
        issues = {entry.id: entry.model_dump() for entry in args.issues}
        for entry in issues.values():
            for artifact_id in entry["evidence_ids"]:
                env.current(artifact_id)
        mandatory = {item["id"]: item for item in env.checks()}
        for key in args.resolved:
            if key not in previous or key in mandatory or key in issues:
                raise ToolInputError(f"Issue {key!r} is unknown or still present. Remove it from resolved.")
        issues = {**{key: item for key, item in previous.items() if key not in args.resolved},
                  **issues, **mandatory}
        decision = "revise" if mandatory or any(i["severity"] == "blocking" for i in issues.values()) else args.decision
        result = {"round": env.state["round"], "draft_version": args.draft_version, "decision": decision,
                  "issues": list(issues.values()), "resolved": args.resolved}
        env.state["reviews"].append(result)
        env.state["issues"] = result["issues"]
        return result

    @registry.tool("release_holdout", "Finalize approved prediction metrics once.", Release, DANGEROUS, "sealed")
    def release_holdout(ctx, args):
        env = ctx.env
        if env.state["final_metrics"] is not None:
            return env.state["final_metrics"]
        experiment = env.active("experiment")
        features = experiment["features"]
        test, _, _ = env.clean_rows(env.frame.loc[env.split["holdout"]], **env.cleaning, holdout=True)
        if test.empty:
            raise ToolInputError("No holdout rows remain after filtering. Use imputation instead.")
        test = test[[*features, env.target]]
        fitted = {}
        data = pd.concat([env.view[[*features, env.target]], test])
        scores, failures = score_models(data, env.target, features, env.numeric, env.task, env.split["train"],
                                        env.split["holdout"], list(dict.fromkeys(["baseline", experiment["winner"]])),
                                        fitted=fitted)
        if not failures:
            env.predictor = fitted[experiment["winner"]]
        metrics = {"metric": experiment["metric"], "scores": scores, "failures": failures,
                   "winner": experiment["winner"], "rows": len(test), "draft_version": args.draft_version}
        env.state["final_metrics"] = metrics
        return metrics

    return registry


def put_analysis(env, args, kind, payload, dependencies):
    slot = f"analysis_{args.slot}"
    current = env.state["active"].get(slot)
    if current and env.state["artifacts"][current]["stat"] != kind:
        raise ToolInputError("This slot belongs to a different tool result. Use a distinct slot for each table or chart.")
    return env.put(slot, kind, payload, dependencies, args.model_dump(exclude={"idempotency_key"}))


def analyze(env, args, kind):
    if args.column not in env.view:
        raise ToolInputError("Choose a column from the current working view.")
    if kind != "summary" and args.group and args.group not in env.view:
        raise ToolInputError("Choose a grouping column from the current working view.")
    series = env.view[args.column]
    seen = series.dropna()
    unit = env.config.get("units", {}).get(args.column, "unspecified")
    payload = {"column": args.column, "unit": unit, "valid": int(seen.size),
               "missing": int(series.isna().sum()), "values": {}}
    if kind == "summary":
        if args.other:
            numeric = env.numeric | ({env.target} if env.task == "regress" and env.split else set())
            if args.other == args.column or not {args.column, args.other} <= numeric:
                raise ToolInputError("Correlation requires two distinct numeric columns. For categorical data, summarize each column or use compare_groups with aggregation='proportion' and a category.")
            pair = env.view[[args.other, args.column]].apply(pd.to_numeric, errors="coerce").dropna()
            value = pair[args.other].corr(pair[args.column]) if len(pair) >= 2 else float("nan")
            payload.update(other=args.other, pairs=pair.head(1000).values.tolist(), pair_count=len(pair),
                           values={"correlation": None if pd.isna(value) else float(value)})
        elif args.column in env.numeric and len(seen):
            counts = seen.value_counts(bins=10, sort=False)
            payload.update(values={key: float(value) for key, value in zip(
                ["min", "q1", "median", "q3", "max"], seen.quantile([0, .25, .5, .75, 1]))},
                histogram={str(interval): int(count) for interval, count in counts.items()})
        elif args.column not in env.numeric:
            counts = seen.value_counts().head(20)
            payload.update(category_count=int(seen.nunique()),
                           values={str(k)[:160]: int(v) for k, v in counts.items()},
                           proportions={str(k)[:160]: float(v / len(seen)) for k, v in counts.items()})
    else:
        is_proportion = args.aggregation == "proportion"
        if is_proportion:
            category = args.category
            if args.column in env.numeric and category is not None:
                try:
                    category = float(category)
                except ValueError:
                    category = None
            if category is None or not seen.eq(category).any():
                raise ToolInputError("For a proportion, supply an observed category as a string.")
            payload.update(category=args.category, unit="proportion")
        elif args.column not in env.numeric and not (env.task == "regress" and args.column == env.target):
            raise ToolInputError("Mean, median and sum require a numeric measure. To compare classes, use aggregation='proportion' and supply a category.")
        payload.update(group=args.group, aggregation=args.aggregation)
        if kind == "time_summary":
            time = env.config.get("time")
            if not time:
                raise ToolInputError("Confirm a timestamp column.")
            dates = pd.to_datetime(env.view[time], errors="coerce", utc=True).dt.tz_convert(None)
            periods = dates.dt.to_period(args.interval)
            if periods.dropna().empty:
                raise ToolInputError("No valid timestamps.")
            first, last = periods.min(), periods.max()
            if last.ordinal - first.ordinal >= 500:
                raise ToolInputError("Choose a coarser interval for this date range.")
            window = pd.period_range(first, last, freq=args.interval)
            dated = periods.dropna()
            measured = periods.loc[series.notna()].dropna()
            gaps = window.difference(dated.unique())
            without_values = window.difference(measured.unique())
            payload.update(start_period=str(first), end_period=str(last),
                           expected_periods=len(window), observed_periods=dated.nunique(),
                           missing_periods=len(gaps), periods_without_values=len(without_values),
                           gaps=[str(period) for period in gaps])
            groups = env.view[args.group] if args.group else pd.Series("", index=series.index)
            table = pd.DataFrame({"group": groups, "period": periods, "value": series.astype(float)})
            table = table.dropna(subset=["period", "group"])
            duplicate = sum(table.duplicated(["group", "period"]).tolist())
            payload.update(time=time, interval=args.interval, invalid_time=int(dates.isna().sum()),
                           duplicate_times=int(pd.DataFrame(list(zip(groups, dates))).dropna().duplicated().sum()),
                           repeated_period_rows=duplicate)
            for label, group in table.groupby("group"):
                by_period = dict(tuple(group.groupby("period")))
                for period in window:
                    cell = by_period.get(period)
                    values = cell["value"].dropna() if cell is not None else pd.Series(dtype=float)
                    key = f"{label} / {period}" if args.group else str(period)
                    add_group(payload, key, values, len(cell) if cell is not None else 0, args.aggregation)
                keys = [f"{label} / {period}" if args.group else str(period) for period in window]
                observed = [key for key in keys if payload["values"][key] is not None]
                if len(observed) >= 2:
                    change = value_difference(payload["values"], observed[0], observed[-1])
                    if args.group:
                        payload.setdefault("changes_by_group", {})[str(label)] = change
                    else:
                        payload["change"] = change
        else:
            for label, group in env.view.groupby(args.group):
                values = group[args.column].dropna()
                if is_proportion:
                    hits = int(values.eq(category).sum())
                    add_group(payload, str(label), values, len(group), args.aggregation,
                              category_hits=hits)
                else:
                    add_group(payload, str(label), values.astype(float), len(group), args.aggregation)
            if len(payload["values"]) == 2 and all(value is not None for value in payload["values"].values()):
                start, end = payload["values"]
                payload["difference"] = value_difference(payload["values"], start, end)
    # Scalar references keep arbitrary category names out of the claim format string.
    if kind != "summary" or "proportions" in payload:
        payload["labels"] = {key: key for key in payload["values"]}
    return put_analysis(env, args, kind, payload, [env.state["active"]["view"]])


def value_difference(values, start, end):
    return {"from": start, "to": end, "value": values[end] - values[start]}


def add_group(payload, key, values, total, aggregation, *, category_hits=None):
    if len(payload["values"]) >= 500:
        raise ToolInputError("Too many groups or periods. Choose a coarser aggregation.")
    valid = len(values)
    counts = {"valid": valid, "rows": total, "missing": total - valid}
    if category_hits is not None:
        counts["category"] = category_hits
        value = category_hits / valid if valid else None
    else:
        value = float(getattr(values, aggregation)()) if valid else None
    payload["values"][key] = value
    payload.setdefault("counts", {})[key] = counts
    if valid and category_hits is None:
        payload.setdefault("quartiles", {})[key] = [float(v) for v in values.quantile([0, .25, .5, .75, 1])]
