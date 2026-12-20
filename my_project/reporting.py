"""Build small, verifiable reports from current artifacts without reading evaluation targets."""

import re

from framework.tools import ToolInputError


def wants_missing_report(env):
    """Distinguish a request for a quality report from a row-selection instruction."""
    if env.config.get("report_missing"):
        return True
    text = f"{env.state['question']} {env.scenario.expected_goal}".lower()
    return bool(re.search(
        r"\b(?:missingness|data quality|missing (?:month|period)|"
        r"(?:report|show|describe|explain|identify|count|list|check|summarize|how many|what fraction|which)\b"
        r"[^.!?;]{0,80}\b(?:missing|nulls?|incomplete)|"
        r"(?:missing|null) (?:value |row )?(?:counts?|rates?|summary))\b|"
        r"(?:сколько|покажи|опиши|посчитай|отчет|отчёт)[^.!?;]{0,60}пропуск",
        text,
    ))


def missing_summary(env):
    return ", ".join(f"{name}: {count}" for name, count in env.view.isna().sum().items() if count) or "None"



def current_results(env):
    for key in env.state["active"].values():
        try:
            item = env.current(key)
        except ToolInputError:
            continue
        yield key, item["stat"], item["payload"]


def default_plot(env):
    """Supply a compatible plot if the analysis produced only tables."""
    results = list(current_results(env))
    if any(stat == "plot" for _, stat, _ in results):
        return None
    for stat in ("time_summary", "compare_groups", "summary"):
        for key, kind, table in results:
            if kind != stat or not table["values"]:
                continue
            title = table["column"]
            if stat == "time_summary":
                plot = "line"
                title += " over time"
            elif stat == "compare_groups":
                plot = "bar"
                title += " by " + table["group"]
            elif "pairs" in table:
                plot = "scatter"
                title += " vs " + table["other"]
            else:
                plot = "histogram" if "histogram" in table else "bar"
            return dict(source=key, kind=plot, title=title[:120], slot="automatic_chart",
                        idempotency_key="runner-default-plot")
    return None


def findings(key, stat, table, chart, show_missing):
    def claim(text, **paths):
        return {
            "text": text, "evidence_ids": [key], "chart_id": chart,
            "values": {name: {"artifact_id": key, "path": path} for name, path in paths.items()},
        }

    if stat == "experiment":
        names = list(table["means"])
        scores = ", ".join(name + " {" + name + "}" for name in names)
        metric = "macro-F1" if table["metric"] == "macro_f1" else "MAE"
        yield claim(f"Mean validation {metric}: " + scores + ".",
                    **{name: ["means", name] for name in names})
        return

    values = table["values"]
    if stat == "time_summary":
        yield claim("{column}: observations in {seen} of {total} calendar periods.",
                    column=["column"], seen=["observed_periods"], total=["expected_periods"])
        if "change" in table:
            yield claim("Change in {column} from {start} to {end}: {amount}.",
                        column=["column"], start=["change", "from"], end=["change", "to"],
                        amount=["change", "value"])
        # Keep endpoints and gaps visible even in a long series.
        labels = list(values)
        order = dict.fromkeys(labels[:1] + labels[-1:] + [k for k in labels if values[k] is None] + labels)
        for label in order:
            if values[label] is None and not show_missing:
                continue
            yield claim("{label} — {aggregation} of {column}: {value}.",
                        label=["labels", label], aggregation=["aggregation"], column=["column"],
                        value=["values", label])
    elif stat == "compare_groups":
        for label in values:
            if values[label] is None and not show_missing:
                continue
            refs = dict(group=["group"], label=["labels", label], column=["column"],
                        value=["values", label], valid=["counts", label, "valid"])
            extra = ""
            if show_missing:
                refs["missing"] = ["counts", label, "missing"]
                extra = ", {missing} missing"
            if table["aggregation"] == "proportion":
                yield claim("{group} = {label} — {hits} of {valid} had {column} = {category} "
                            "(share {value}" + extra + ").",
                            hits=["counts", label, "category"], category=["category"], **refs)
            else:
                yield claim("{group} = {label} — {aggregation} of {column}: {value} "
                            "({valid} observed" + extra + ").", aggregation=["aggregation"], **refs)
    elif "pairs" in table:
        yield claim("Correlation between {column} and {other}: {value}.",
                    column=["column"], other=["other"], value=["values", "correlation"])
    elif "histogram" in table:
        yield claim("{column}: median {median}, range {low} to {high}.", column=["column"],
                    median=["values", "median"], low=["values", "min"], high=["values", "max"])
    else:
        for label in values:
            yield claim("{column} = {label}: {count} observations.", column=["column"],
                        label=["labels", label], count=["values", label])


def build_draft(env):
    show_missing = wants_missing_report(env)
    results = list(current_results(env))
    charts = {key: data["source"] for key, stat, data in results if stat == "plot"}
    charts = dict(list(charts.items())[:3])
    sources = {source: key for key, source in charts.items()}
    priority = {"experiment": 0, "time_summary": 1, "compare_groups": 2, "summary": 3}
    tables = [(key, stat, data) for key, stat, data in results if stat in priority]
    tables.sort(key=lambda t: (priority[t[1]], t[0] not in sources))
    claims = []
    for key, stat, table in tables:
        for finding in findings(key, stat, table, sources.get(key), show_missing):
            claims.append(dict(finding, claim_id=f"finding_{len(claims)}"))
            if len(claims) == 10:
                break
        if len(claims) == 10:
            break
    if not claims:
        return None
    population = "training partition" if env.split else "prepared dataset"
    methods = "Descriptive statistics use observed values."
    if env.split:
        required = env.cleaning.get("keep_complete")
        if required:
            methods += " Each partition uses complete observations for " + ", ".join(required) + "."
        methods += (" Each training fold fits its own median and most frequent category imputers. "
                    "Validation selects the model before holdout evaluation.")
    return dict(
        population=f"{len(env.view)} rows in the {population}.",
        quality=("Missing values by column — " + missing_summary(env))[:600] if show_missing else "Observed values.",
        methods=methods,
        claims=claims, charts=list(charts),
        limitations="Findings describe the supplied data. Differences do not establish causation.",
        recommendations=[dict(action="Check representativeness before generalizing.",
                              basis="Coverage outside this sample is unknown.")],
    )
