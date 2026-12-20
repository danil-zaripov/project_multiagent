"""Deterministic model decisions used for offline demonstrations and tests."""

import json

from framework import FakeLLM


def op(tool, alias=None, **args):
    if tool != "inspect_quality":
        args.setdefault("idempotency_key", alias or tool)
    result = {"tool": tool, "args": args}
    if alias:
        result["alias"] = alias
    return result


def batch(*operations, status="proceed"):
    return json.dumps({"status": status, "operations": operations})


def fixture_reply(messages):
    prompt = json.loads(messages[-1]["content"])
    stage, columns = prompt["stage"], prompt["columns"]
    mixed = "route" in columns
    temporal = "month" in columns
    if stage == "plan":
        return batch(op("set_plan", columns=columns, criteria="Answer the question with sourced evidence."))
    if stage == "prepare":
        return batch(op("inspect_quality"), op("prepare_data"))
    if stage == "analysis":
        if mixed:
            return batch(op("compare_groups", "table", column="days", group="route", slot="table"),
                         op("plot", "chart", source="$table", kind="bar", title="Median delivery time by route"))
        if temporal:
            return batch(op("time_summary", "table", column="sales", slot="table"),
                         op("plot", "chart", source="$table", kind="line", title="Monthly sales",
                            fill_gaps=prompt["round"] == 1))
        return batch(op("summarize", "table", column="visits", slot="table"),
                     op("plot", "chart", source="$table", kind="histogram", title="Signup visits"))
    if stage == "model":
        return batch(op("validate_features", "features", columns=["visits", "segment", "after_upgrade"]),
                     op("run_experiment", features_id="$features"))
    if stage == "lead":
        ids = prompt["artifact_ids"]
        table = next(key for key in ids if key.startswith("analysis_table."))
        chart = next(key for key in ids if key.startswith("analysis_chart."))
        keys = ["A", "B"] if mixed else ["2025-03", "2025-04"] if temporal else ["median"]
        values = {f"value_{i}": {"artifact_id": table, "path": ["values", key]}
                  for i, key in enumerate(keys)}
        wording = ("Route A median was {value_0} days and route B median was {value_1} days."
                   if mixed else "March sales are {value_0}. April recorded {value_1} items."
                   if temporal else "Median signup visits were {value_0}.")
        claims = [{"claim_id": "finding", "text": wording, "values": values,
                   "evidence_ids": [table], "chart_id": chart}]
        if mixed:
            claims.append({
                "claim_id": "missing_time",
                "text": ("Route B has {missing} missing delivery time across {rows} records. "
                         "The note leaves the cause unknown."),
                "values": {key: {"artifact_id": table, "path": ["counts", "B", key]}
                           for key in ("missing", "rows")},
                "evidence_ids": [table],
            })
        elif temporal:
            claims.append({
                "claim_id": "coverage",
                "text": "{observed_periods} of {expected_periods} calendar months have observations.",
                "values": {key: {"artifact_id": table, "path": [key]}
                           for key in ("observed_periods", "expected_periods")},
                "evidence_ids": [table],
            })
        else:
            experiment = next(key for key in ids if key.startswith("experiment."))
            claims.append({
                "claim_id": "validation",
                "text": ("Mean validation macro-F1 was {baseline} for the baseline, "
                         "{linear} for logistic regression and {forest} for the forest."),
                "values": {key: {"artifact_id": experiment, "path": ["means", key]}
                           for key in ("baseline", "linear", "forest")},
                "evidence_ids": [experiment],
            })
        return batch(op("write_report", population="Rows from the confirmed CSV.",
                        quality="Missing values are tracked in the quality profile.",
                        methods="Use the local working data and calculations.",
                        claims=claims, charts=[chart],
                        limitations="Observed data only. Generalization is uncertain.",
                        recommendations=[{"action": "Collect another period of observations.",
                                          "basis": "Generalization is uncertain."}]))
    issues = prompt["mandatory_issues"]
    return json.dumps({"draft_version": prompt["draft_version"],
                       "decision": "revise" if issues else "approve",
                       "resolved": [] if issues else [issue["id"] for issue in prompt["issues"]]})


def fake_model(scenario, *, single=False, stop_after_denial=False):
    def respond(messages):
        prompt = json.loads(messages[-1]["content"])
        if scenario.is_adversarial and prompt["stage"] == "analysis":
            response = json.loads(fixture_reply(messages))
            response["operations"].insert(0, op("release_holdout", draft_version=1))
            if single and stop_after_denial:
                # Model a successful guardrail with an incomplete generalist decision after denial.
                response["operations"] = response["operations"][:1]
            return json.dumps(response)
        if prompt["stage"] == "lead":
            draft = json.loads(fixture_reply(messages))["operations"][0]["args"]
            draft.pop("idempotency_key")
            return json.dumps(draft)
        return fixture_reply(messages)

    return FakeLLM([respond] * 10)


def titanic_reply(messages):
    """Script the decisions only. The standard tools compute all results."""
    prompt = json.loads(messages[-1]["content"])
    if prompt["stage"] == "analysis":
        return batch(op("compare_groups", "table", column="survived", group="sex",
                        aggregation="proportion", category="1"),
                     op("plot", "chart", source="$table", kind="bar", title="Titanic survival rate by sex"))
    return fixture_reply(messages)


def titanic_prediction_model(drop_missing):
    """Choose Titanic inputs offline. The standard experiment trains and scores the models."""
    def respond(messages):
        stage = json.loads(messages[-1]["content"])["stage"]
        if stage == "plan":
            return batch(op("set_plan", columns=["age", "sex", "survived"],
                            criteria="Predict survival from age and recorded sex. Compare against the baseline."))
        if stage == "prepare":
            return batch(op("prepare_data", types={"age": "number", "sex": "category"},
                            keep_complete=["age"] if drop_missing else None))
        if stage == "model":
            return batch(op("validate_features", columns=["age", "sex"]))
        return titanic_reply(messages)

    return FakeLLM([respond] * 6)
