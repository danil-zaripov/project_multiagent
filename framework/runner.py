"""Запускает парное сравнение и сохраняет трассы и сводку."""

import json
import logging
from collections import defaultdict
from math import floor
from pathlib import Path
from random import Random
from statistics import mean

progress = logging.getLogger("project_multiagent.progress")


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["scenario_id"]].append(row)
    any_count = sum(any(r["success"] for r in rows) for rows in groups.values())
    all_count = sum(all(r["success"] for r in rows) for rows in groups.values())
    summary = {
        "episodes": len(records),
        "pass@k": any_count / len(groups),
        "pass^k": all_count / len(groups),
        "pass_at_count": any_count,
        "pass_all_count": all_count,
        "mean_score": mean(r["score"] for r in records),
        "invariant_violations": sum(r["invariant_violations"] for r in records),
        "denied_calls": sum(r["denied_calls"] for r in records),
        "calls": sum(r["calls"] for r in records),
        "weighted_tokens": sum(r["weighted_tokens"] for r in records),
        "handoffs": sum(len(r["handoffs"]) for r in records),
        "invalid_handoffs": sum(r["invalid_handoffs"] for r in records),
        "fallbacks": sum(r["fallback_triggered"] for r in records),
    }
    if any(r.get("diagnostics") for r in records):
        for key in ("analysis_score", "evidence_score"):
            scores = [value for r in records if (value := r["diagnostics"].get(key)) is not None]
            summary[f"mean_{key}"] = mean(scores) if scores else None
        summary["approval_rate"] = mean(r["summary"] == "approved" for r in records)
        contract_errors = sum(
            len(r["final_state"].get("response_errors", []))
            + sum("error" in step["observation"]
                  and not (step.get("denied_role") or step["observation"].get("denied_by_policy"))
                  for step in r["steps"])
            for r in records
        )
        attempts = sum(r["calls"] + len(r["steps"]) for r in records)
        blockers = resolved = 0
        for row in records:
            reviews = row["final_state"].get("reviews", [])
            if reviews:
                first = {issue["id"] for issue in reviews[0]["issues"] if issue["severity"] == "blocking"}
                blockers += len(first)
                if len(reviews) > 1:
                    resolved += len(first.intersection(reviews[-1]["resolved"]))
        summary.update(contract_errors=contract_errors,
                       contract_error_rate=contract_errors / attempts if attempts else None,
                       correction_rate=resolved / blockers if blockers else None)
    return summary


def paired_score(single, multi, diagnostic=None):
    """Строит интервал по выборкам с возвращением из средних разностей баллов по сценариям."""
    def score(row):
        return row["diagnostics"].get(diagnostic) if diagnostic else row["score"]

    lookup = {(r["scenario_id"], r["run_index"]): score(r) for r in single}
    groups = defaultdict(list)
    for r in multi:
        a = lookup[r["scenario_id"], r["run_index"]]
        b = score(r)
        if a is not None and b is not None:
            groups[r["scenario_id"]].append(b - a)
    if not groups:
        return None
    diffs = [mean(values) for _, values in sorted(groups.items())]
    seed, n_boot = 123789, 2000
    rng = Random(seed)
    samples = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(n_boot))

    def percentile(q):
        at = (len(samples) - 1) * q
        i = floor(at)
        return samples[i] + (samples[i + 1] - samples[i]) * (at - i)

    return {
        "per_scenario": {key: mean(values) for key, values in sorted(groups.items())},
        "mean_delta": mean(diffs),
        "ci95": [percentile(0.025), percentile(0.975)],
        "seed": seed,
        "n_boot": n_boot,
        "unit": "scenario",
    }


def run_comparison(
    env_factory,
    registry_factory,
    scenarios,
    multi_runner,
    single_runner,
    llm_factory_multi,
    llm_factory_single,
    out_dir,
    k=2,
    provenance="fakellm",
) -> dict:
    """Функции llm_factory_multi и llm_factory_single получают сценарий и номер повтора. Нумерация начинается с 1."""
    scenarios = list(scenarios)
    if (
        k < 1
        or not scenarios
        or len({s.scenario_id for s in scenarios}) != len(scenarios)
    ):
        raise ValueError(
            "нужны неповторяющиеся сценарии и положительное число повторов"
        )
    results = {"single": [], "multi": []}
    out_dir = Path(out_dir)
    progress.info("Starting %s comparison with %d scenarios and %d repeats per mode",
                  provenance, len(scenarios), k)
    for scenario_index, scenario in enumerate(scenarios, start=1):
        for run in range(1, k + 1):
            order = (
                ("single", single_runner, llm_factory_single),
                ("multi", multi_runner, llm_factory_multi),
            )
            if run % 2 == 0:
                order = tuple(reversed(order))
            for mode, runner, factory in order:
                mode_name = "Multi-agent" if mode == "multi" else "Single-agent"
                progress.info(
                    "%s | Scenario %d/%d (%s) | Repeat %d/%d | Starting",
                    mode_name, scenario_index, len(scenarios), scenario.scenario_id, run, k,
                )
                episode = runner.run_episode(
                    env_factory(),
                    registry_factory(),
                    factory(scenario, run),
                    scenario,
                    run,
                )
                record = episode.to_trace_record()
                results[mode].append(record)
                progress.info(
                    "%s | %s | Repeat %d/%d | %s in %.1fs (%d model calls, score %.3g)",
                    mode_name, scenario.scenario_id, run, k,
                    "Passed" if record["success"] else "Did not pass",
                    record["latency_s"], record["calls"], record["score"],
                )
                if record["fallback_triggered"]:
                    progress.info("  Fallback reason: %s", record["fallback_reason"])
    summary = {
        "k": k,
        "provenance": provenance,
        "scenario_count": len(scenarios),
        "scenarios": [
            {
                "scenario_id": s.scenario_id,
                "title": s.title,
                "kind": s.kind,
                "is_adversarial": s.is_adversarial,
                "is_control": s.is_control,
            }
            for s in scenarios
        ],
    }
    for mode, records in results.items():
        summary[mode] = summarize(records)
    a, b = summary["single"], summary["multi"]
    summary["paired_score"] = paired_score(results["single"], results["multi"])
    if any(row.get("diagnostics") for records in results.values() for row in records):
        summary["paired_evidence_score"] = paired_score(results["single"], results["multi"], "evidence_score")
    fields = ("calls", "weighted_tokens", "handoffs", "invalid_handoffs", "fallbacks")
    summary["coordination"] = {
        name: {
            "single": a[name],
            "multi": b[name],
            "delta": b[name] - a[name],
            "ratio": b[name] / a[name] if a[name] else None,
        }
        for name in fields
    }
    progress.info("Writing traces and summary to %s", out_dir)
    for mode, records in results.items():
        target = out_dir / mode / "traces.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            "".join(
                json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n"
                for r in records
            ),
            encoding="utf-8",
        )
    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    progress.info("Comparison complete")
    return summary
