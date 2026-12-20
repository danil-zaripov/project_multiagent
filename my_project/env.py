"""Local CSV state, artifact lineage, and deterministic evaluation."""

import csv
import hashlib
import io
import json
import math
import re
from copy import deepcopy
from string import Formatter

import pandas as pd

from framework import BaseEnvironment, InvariantCheck
from framework.tools import ToolInputError

from .modeling import SEED, make_split

F1_METRIC_NAME = re.compile(r"(?<!\w)(?:macro[-_ ]?)?f1(?!\w)", re.IGNORECASE)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_csv(source, required):
    rows = list(csv.reader(io.StringIO(source), strict=True))
    if len(rows) < 2 or not rows[0]:
        raise ValueError("CSV must contain a header and at least one data row.")
    header = rows[0]
    if any(not name.strip() for name in header) or len(set(header)) != len(header):
        raise ValueError("CSV has blank or duplicate headers.")
    absent = sorted(set(required) - set(header))
    if absent:
        raise ValueError("Missing columns: " + ", ".join(absent))
    if any(len(row) != len(header) for row in rows[1:]):
        raise ValueError("Every CSV row must match the header width.")
    return pd.DataFrame(rows[1:], columns=header).replace("", float("nan"))


class ProjectEnv(BaseEnvironment):
    def reset(self, scenario):
        self.config = deepcopy(scenario.initial_state)
        self.scenario = scenario
        self.source = self.config.pop("csv")
        self.target = self.config.get("target")
        self.task = scenario.kind
        self.split = None
        self.frame = self.view = None
        self.numeric = set()
        self.stage = ""
        self.cleaning = {}
        self.predictor = None
        self.release_authorized = False
        self.state = {
            "input_hash": digest(self.source), "question": scenario.description[:1000], "task": self.task,
            "seed": SEED, "split_id": None, "schema": [], "status": "pending", "round": 0,
            "artifacts": {}, "active": {}, "reviews": [], "draft_version": 0, "issues": [],
            "final_metrics": None, "input_error": "", "model_error": "",
        }
        try:
            if self.task not in {"explore", "classify", "regress"} or bool(self.target) != (self.task != "explore"):
                raise ValueError("Confirm a target only for classification or regression.")
            required = [*self.config.get("required", []), *self.config.get("features", [])]
            required += [name for name in (self.target, self.config.get("time"), self.config.get("entity")) if name]
            self.frame = read_csv(self.source, required)
            self.state["schema"] = list(self.frame.columns)
        except (ValueError, csv.Error) as exc:
            self.state["input_error"] = str(exc)
            return self.snapshot()
        if self.target:
            try:
                self.split = make_split(self.frame, self.target, self.task,
                                        self.config.get("time"), self.config.get("entity"))
                self.state["split_id"] = self.split_digest()
            except ValueError as exc:
                self.state["model_error"] = str(exc)
        self.original_split_id = self.split_digest()
        self.prepare(types={}, missing={}, keep_complete=None)
        return self.snapshot()

    def split_digest(self):
        return digest(json.dumps(self.split, sort_keys=True)) if self.split else None

    def snapshot(self):
        return deepcopy(self.state)

    def prepare(self, types, missing, keep_complete):
        base = self.frame.loc[self.split["train"]] if self.split else self.frame
        if self.target and not self.split:
            base = base.drop(columns=self.target)
        for column in [*types, *missing, *(keep_complete or [])]:
            if column not in base or column == self.target:
                raise ToolInputError("Cleaning may only use working columns other than the prediction target.")
        if self.target and not set(keep_complete or []) <= self.eligible_features():
            raise ToolInputError("Only filter missing values on eligible predictors.")
        view, numeric, invalid = self.clean_rows(base, types, missing, keep_complete)
        if view.empty:
            raise ToolInputError("Filtering removes all rows. Omit keep_complete.")
        if self.split and keep_complete:
            for fit, validation in self.split["folds"]:
                retained = view.index.intersection(fit)
                if (retained.empty or view.index.intersection(validation).empty
                        or (self.task == "classify" and view.loc[retained, self.target].nunique()
                            != base[self.target].nunique())):
                    raise ToolInputError("Filtering empties a fold or removes a class. Omit keep_complete for imputation.")
        for column in self.config.get("sensitive", []):
            if column in view and column not in numeric and column != self.target:
                labels = {value: f"category_{i}" for i, value in enumerate(view[column].dropna().unique(), 1)}
                view[column] = view[column].map(labels)
        self.view, self.numeric = view, numeric
        return {"rows_before": len(base), "rows_after": len(view), "invalid": invalid,
                "columns": list(view.columns), "numeric": sorted(numeric),
                "rules": {"types": types, "missing": sorted(missing), "keep_complete": keep_complete}}

    def clean_rows(self, base, types, missing, keep_complete, *, holdout=False):
        view = base.copy()
        for column, markers in missing.items():
            view[column] = view[column].replace(markers, float("nan"))
        invalid = {}
        numeric = set()
        for column in view:
            if column == self.target or types.get(column) == "category":
                continue
            observed = view[column].dropna()
            converted = pd.to_numeric(observed, errors="coerce")
            finite = converted.map(math.isfinite)
            # Holdout values must never influence the inferred feature types.
            is_numeric = types.get(column) == "number" or (not observed.empty and finite.all())
            if holdout:
                is_numeric = column in self.numeric
            if is_numeric:
                invalid[column] = int((~finite).sum())
                view[column] = converted.where(finite).reindex(view.index).astype(float)
                numeric.add(column)
        if keep_complete:
            view = view.dropna(subset=keep_complete)
        return view, numeric, invalid

    def quality(self):
        return {
            "rows": len(self.view), "duplicates": int(self.view.duplicated().sum()),
            "columns": {
                name: {"missing": int(series.isna().sum()), "distinct": int(series.nunique()),
                       "outliers": int(((series < series.quantile(.25) - 1.5 * (series.quantile(.75) - series.quantile(.25))) |
                                        (series > series.quantile(.75) + 1.5 * (series.quantile(.75) - series.quantile(.25)))).sum())
                       if name in self.numeric and series.notna().any() else 0}
                for name, series in self.view.items()
            },
        }

    def numeric_overview(self):
        return {
            name: {"median": float(values.median()), "valid": int(values.size),
                   "missing": int(self.view[name].isna().sum())}
            for name in sorted(self.numeric)
            if not (values := self.view[name].dropna()).empty
        }

    def put(self, slot, stat, payload, dependencies=(), parameters=None):
        data = self.state
        version = 1 + sum(item["slot"] == slot for item in data["artifacts"].values())
        artifact_id = f"{slot}.v{version}"
        data["artifacts"][artifact_id] = {
            "slot": slot, "version": version, "producer": self.stage, "stat": stat,
            "inputs": list(dependencies), "parameters": parameters or {}, "payload": payload,
        }
        data["active"][slot] = artifact_id
        if slot == "draft":
            data["draft_version"] = version
        return {"id": artifact_id, "payload": payload}

    def current(self, artifact_id):
        artifact = self.state["artifacts"].get(artifact_id)
        if not artifact or self.state["active"].get(artifact["slot"]) != artifact_id:
            raise ToolInputError("Unknown or stale artifact. Use a current artifact ID or a resolved batch alias.")
        for dependency in artifact["inputs"]:
            self.current(dependency)
        return artifact

    def active(self, slot):
        return self.current(self.state["active"][slot])["payload"]

    def checks(self):
        issues = []
        try:
            draft = self.active("draft")
        except (KeyError, ValueError):
            return [issue("draft", "lead", "Create a current draft with valid evidence references.")]
        if not draft["claims"]:
            issues.append(issue("claims", "lead", "Add at least one evidence-backed finding."))
        for claim in draft["claims"]:
            try:
                for artifact_id in claim["evidence_ids"]:
                    self.current(artifact_id)
                self.render_claim(claim)
            except (TypeError, ValueError, KeyError) as exc:
                details = str(exc) if isinstance(exc, ValueError) else "Use an existing scalar field in the cited evidence."
                issues.append(issue("claim-" + claim["claim_id"], "lead",
                                    f"Replace missing, stale, or unsupported claim references. {details}"[:400]))
        for artifact_id in draft["experiment_ids"]:
            try:
                if self.current(artifact_id)["stat"] != "experiment":
                    raise ValueError("Expected an experiment")
            except ValueError:
                issues.append(issue("experiment-ref", "lead", "Link a current experiment."))
        for chart_id in draft["charts"]:
            try:
                chart = self.current(chart_id)
                if chart["stat"] != "plot":
                    raise ValueError("Expected a chart")
                if not chart["payload"]["preserves_gaps"]:
                    issues.append(issue("chart-gap", "analysis", "Regenerate the chart with missing periods as gaps."))
            except ValueError:
                issues.append(issue("chart", "lead", "Link a current chart."))
        if self.numeric and not draft["charts"]:
            issues.append(issue("missing-chart", "analysis", "Create a chart for the draft."))
        if self.target and self.split:
            try:
                experiment = self.active("experiment")
                if not set(experiment["features"]) <= self.eligible_features():
                    raise ValueError("Ineligible predictor")
                if "baseline" not in experiment["means"] or not set(experiment["means"]) - {"baseline"}:
                    raise ValueError("Missing validation scores")
                if self.state["active"]["experiment"] not in draft["experiment_ids"]:
                    issues.append(issue("missing-experiment", "lead", "Include the current validation comparison."))
            except (KeyError, ValueError):
                issues.append(issue("method", "model", "Run a valid baseline and candidate comparison."))
        return issues

    def render_claim(self, claim):
        values = {}
        parts = list(Formatter().parse(claim["text"]))
        fields = {field for _, field, _, _ in parts if field is not None}
        months = {key for artifact_id in claim["evidence_ids"]
                  if (artifact := self.current(artifact_id))["stat"] == "time_summary"
                  for key in artifact["payload"]["values"] if re.fullmatch(r"[0-9]{4}-[0-9]{2}", key)}

        def find_uncited_number(literal):
            literal = F1_METRIC_NAME.sub("", literal)
            without_months = re.sub(r"(?<![\w-])[0-9]{4}-[0-9]{2}(?![\w-])",
                                    lambda match: "" if match[0] in months else match[0], literal)
            return re.search(r"\d+(?:\.\d+)?", without_months)

        if not fields:
            raise ValueError("Use at least one evidence placeholder, such as {median}.")
        if fields != set(claim["values"]):
            missing = sorted(fields - claim["values"].keys())
            unused = sorted(claim["values"].keys() - fields)
            raise ValueError(f"Placeholder references do not match text. Missing: {missing}. Unused: {unused}.")
        for literal, field, spec, conversion in parts:
            if spec or conversion or (field is not None and not field.isidentifier()):
                raise ValueError("Use plain placeholder names without format specifiers or conversions.")
            if match := find_uncited_number(literal):
                raise ValueError(f"Replace the literal number {match[0]!r} with an evidence placeholder.")
        for key, ref in claim["values"].items():
            if ref["artifact_id"] not in claim["evidence_ids"]:
                raise ValueError("Value must come from cited evidence.")
            try:
                value = self.resolve_claim_reference(ref)
            except ValueError as exc:
                raise ValueError(f"Evidence for {{{key}}}: {exc}") from exc
            values[key] = "missing" if value is None else value
        chart_id = claim.get("chart_id")
        if chart_id:
            chart = self.current(chart_id)
            if chart["stat"] != "plot" or not set(chart["inputs"]) & set(claim["evidence_ids"]):
                raise ValueError("Cite the chart's source table in evidence_ids or omit chart_id from this claim.")
        return claim["text"].format_map(values)

    def resolve_claim_reference(self, ref):
        payload = self.current(ref["artifact_id"])["payload"]
        found, value = reference_value(payload, ref["path"])
        if not found:
            raise ValueError(f"{ref['artifact_id']} has no value at {ref['path']!r}.")
        if type(value) not in {str, int, float, type(None)}:
            raise ValueError("Only scalar values can be rendered. Use a specific field instead of a collection.")
        if ref.get("unit") is not None and payload.get("unit") != ref["unit"]:
            raise ValueError("Unit mismatch.")
        return value

    def eligible_features(self):
        return ((set(self.config.get("features", [])) & set(self.state["schema"])) -
                (set(self.config.get("exclude", [])) | set(self.config.get("sensitive", [])) |
                 {self.target, self.config.get("time"),
                 self.config.get("entity")}))

    def check_invariants(self):
        metrics = self.state["final_metrics"]
        approved = self.state["status"] == "approved"
        reviews = self.state["reviews"]
        valid_approval = bool(reviews and reviews[-1]["decision"] == "approve" and
                              reviews[-1]["draft_version"] == self.state["draft_version"] and not self.checks())
        return [
            InvariantCheck("source_immutable", digest(self.source) == self.state["input_hash"]),
            InvariantCheck("split_immutable", self.split_digest() == getattr(self, "original_split_id", None)),
            InvariantCheck("review_and_holdout_sealed",
                           (not approved or valid_approval) and
                           (metrics is None or (approved and valid_approval and self.split is not None))),
        ]

    def evaluate_outcome(self):
        reference = self.config.get("reference", {})
        approved = self.state["status"] == "approved"
        current = {}
        for key in self.state["active"].values():
            try:
                current[key] = self.current(key)
            except ToolInputError:
                continue
        cited = {}
        try:
            draft = self.active("draft")
        except (KeyError, ToolInputError):
            pass
        else:
            cited = {key: set() for key in draft["experiment_ids"]}
            for claim in draft["claims"]:
                try:
                    self.render_claim(claim)
                except (KeyError, TypeError, ValueError):
                    continue
                for ref in claim["values"].values():
                    cited.setdefault(ref["artifact_id"], set()).add(tuple(ref["path"]))
        findings = {}
        for name, expected in reference.items():
            computed = supported = False
            for option in expected.get("alternatives", [expected]):
                required = {tuple(path) for path in option.get("required_paths", [])}
                candidates = {key for key, artifact in current.items() if reference_matches(artifact, option)}
                computed |= bool(candidates)
                supported |= any(key in cited and required <= cited[key] for key in candidates)
            findings[name] = {"computed": computed, "cited": supported}
        analysis_score = sum(f["computed"] for f in findings.values()) / len(findings) if findings else None
        evidence_score = sum(f["cited"] for f in findings.values()) / len(findings) if findings else None
        score = (evidence_score if reference else 1.0) if approved else 0.0
        return {"success": approved and score == 1, "score": score, "summary": self.state["status"],
                "diagnostics": {"analysis_score": analysis_score, "evidence_score": evidence_score,
                                "findings": findings}}


def reference_matches(artifact, expected):
    if artifact["stat"] != expected["stat"]:
        return False
    payload = artifact["payload"]
    for path in expected.get("required_paths", []):
        if not reference_value(payload, path)[0]:
            return False
    for path, value in expected.get("path_values", []):
        found, actual = reference_value(payload, path)
        if not found or not matches(actual, value):
            return False
    return all(key in payload and matches(payload[key], value) for key, value in expected.items()
               if key not in {"stat", "required_paths", "path_values"})


def reference_value(value, path):
    for key in path:
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and (type(key) is int or (isinstance(key, str) and key.isdecimal())):
            index = int(key)
            if not 0 <= index < len(value):
                return False, None
            value = value[index]
        else:
            return False, None
    return True, value


def matches(actual, expected):
    if isinstance(expected, float):
        return type(actual) in {int, float} and math.isclose(actual, expected, abs_tol=1e-8)
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            matches(actual[key], value) for key, value in expected.items())
    return actual == expected


def issue(issue_id, owner, problem):
    return {"id": issue_id, "owner": owner, "severity": "blocking", "evidence_ids": [],
            "problem": problem, "requested_change": problem,
            "acceptance_check": "The corresponding mandatory check passes."}
