"""Render approved evidence and separate preliminary progress from released results."""

import io
import json
from zipfile import ZIP_DEFLATED, ZipFile

import plotly.graph_objects as go

from .reporting import missing_summary, wants_missing_report


def chart_figure(chart, table):
    values = table["values"]
    kind = chart["kind"]
    if kind == "histogram":
        bins = table["histogram"]
        traces = [go.Bar(x=list(bins), y=list(bins.values()), name="Bin count")]
    elif kind == "scatter":
        pairs = table["pairs"]
        traces = [go.Scatter(x=[x for x, _ in pairs], y=[y for _, y in pairs], mode="markers")]
    elif kind == "box":
        quartiles = table["quartiles"]
        traces = [go.Box(x=list(quartiles), lowerfence=[q[0] for q in quartiles.values()],
                         q1=[q[1] for q in quartiles.values()], median=[q[2] for q in quartiles.values()],
                         q3=[q[3] for q in quartiles.values()], upperfence=[q[4] for q in quartiles.values()])]
    elif kind == "line":
        grouped = {}
        for label, amount in values.items():
            group, _, period = label.rpartition(" / ")
            grouped.setdefault(group, []).append((period, amount))
        traces = [go.Scatter(x=[period for period, _ in points], y=[amount for _, amount in points],
                             name=group or table["column"], connectgaps=False, mode="lines+markers")
                  for group, points in grouped.items()]
    else:
        traces = [go.Bar(x=list(values), y=list(values.values()))]
    figure = go.Figure(traces)
    title = chart["title"]
    if chart["aggregation"]:
        title += f" · {chart['aggregation']}"
    figure.update_layout(title=title, xaxis_title=chart["x"], yaxis_title=chart["y"])
    if kind == "bar" and chart["aggregation"] == "proportion":
        figure.update_yaxes(range=[0, 1], tickformat=".0%", title=f"{table['column']} = {table['category']}")
        figure.update_traces(texttemplate="%{y:.1%}", textposition="auto", hovertemplate="%{x}: %{y:.1%}<extra></extra>")
    return figure


def render_report(env):
    status = env.state["status"]
    intro = f"# Data analysis\n\n**{status.capitalize()}**\n\n{env.state['question']}\n"
    if env.state["input_error"]:
        return intro + "\n" + env.state["input_error"], {}
    if status != "approved":
        notes = [item["problem"] for item in env.state["issues"]]
        if env.state.get("fallback_reason"):
            notes.append(env.state["fallback_reason"])
        if env.state["model_error"]:
            notes.append(env.state["model_error"])
        if env.view is not None:
            notes.append(f"Working data contains {len(env.view)} rows.")
            if wants_missing_report(env):
                notes.append("Missing values by column — " + missing_summary(env))
        draft = env.state["active"].get("draft")
        if draft and env.state["reviews"] and env.state["reviews"][-1]["decision"] == "approve":
            notes.extend(env.render_claim(claim) for claim in env.active("draft")["claims"])
        return intro + "\n" + "\n".join(f"- {note}" for note in notes), {}
    draft = env.active("draft")
    sections = [intro]
    for title, key in [("Population", "population"), ("Data quality", "quality"), ("Methods", "methods")]:
        if key == "quality" and not wants_missing_report(env):
            continue
        sections.append(f"## {title}\n\n{draft[key]}")
    sections.append("## Findings\n\n" + "\n".join(
        f"- {env.render_claim(claim)} ({', '.join(claim['evidence_ids'])})" for claim in draft["claims"]))
    figures = {}
    for artifact_id in draft["charts"]:
        chart = env.current(artifact_id)["payload"]
        table = env.current(chart["source"])["payload"]
        figures[artifact_id] = chart_figure(chart, table)
        sections.append(f"[{chart['title']}](charts/{artifact_id}.html)")
    for artifact_id in draft["experiment_ids"]:
        experiment = env.current(artifact_id)["payload"]
        rows = [f"| {name} | {value:.4f} | {experiment['spread'][name]:.4f} |"
                for name, value in experiment["means"].items()]
        sections.append(f"## Validation ({experiment['metric']})\n\n"
                        "| Model | Mean | Fold SD |\n|---|---:|---:|\n" + "\n".join(rows))
    if env.state["final_metrics"]:
        metrics = env.state["final_metrics"]
        rows = [f"| {name} | {score:.4f} |" for name, score in metrics["scores"].items()]
        sections.append(f"## Sealed holdout ({metrics['metric']})\n\n"
                        "| Model | Score |\n|---|---:|\n" + "\n".join(rows))
    sections.extend(["## Limitations\n\n" + draft["limitations"],
                     "## Next steps\n\n" + "\n".join(f"{i}. {item['action']} ({item['basis']})"
                                                      for i, item in enumerate(draft["recommendations"], 1))])
    return "\n\n".join(sections), figures


def export_bundle(report, figures, result):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("report.md", report)
        archive.writestr("trace.json", json.dumps(result.to_trace_record(), ensure_ascii=False, allow_nan=False, indent=2))
        for artifact_id, figure in figures.items():
            archive.writestr(f"charts/{artifact_id}.html", figure.to_html(include_plotlyjs=True))
    return buffer.getvalue()
