"""Streamlit entry point for confirmed user CSV analyses."""

import csv
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
import streamlit as st

from framework import ScenarioSpec, load_gateway_llm

from my_project.agents import ProjectOrchestrator, build_single
from my_project.budget import BudgetedClient
from my_project.env import ProjectEnv, digest, read_csv
from my_project.report import export_bundle, render_report
from my_project.tools import build_registry


def main():
    st.title("CSV analysis")
    if st.checkbox("Titanic survival demo (offline)"):
        from framework import FakeLLM
        from my_project.fake_scripts import titanic_reply

        st.info("Offline demo with scripted tool choices, local calculations and automated checks.")
        source = (Path(__file__).resolve().parents[1] / "datasets/titanic/data.csv").read_text()
        question = "Create a chart of Titanic survivability by gender."
        scenario = ScenarioSpec(uuid4().hex, question, "explore", question, {"csv": source}, question)
        env = ProjectEnv()
        env.reset(scenario)
        run_analysis(env, scenario, ProjectOrchestrator(), FakeLLM([titanic_reply] * 10))
        return
    if st.checkbox("Class scenarios (offline)"):
        from my_project.fake_scripts import fake_model
        from my_project.scenarios import SCENARIOS

        scenario = st.selectbox("Scenario", SCENARIOS, format_func=lambda item: item.scenario_id)
        st.info("Scripted tool choices. Calculations, report, checks and scoring run locally.")
        st.write(scenario.expected_goal)
        signature = ("scenario", scenario.scenario_id)
        saved = st.session_state.get("trained")
        if not saved or saved[0] != signature:
            env = ProjectEnv()
            result = run_analysis(env, scenario, ProjectOrchestrator(), fake_model(scenario), display=False)
            st.session_state.trained = signature, env, result
        result = st.session_state.trained[2]
        st.metric("Scenario score", f"{result.score:.0%}")
        show_training(signature)
        with st.expander("Workflow"):
            for step in result.steps:
                st.write(step["role"], step["tool"], "✓" if "result" in step["observation"] else "blocked")
        return
    if st.checkbox("Train a Titanic survival model (offline)"):
        from my_project.fake_scripts import titanic_prediction_model

        st.info("Scripted agent choices. The models train locally on the bundled Titanic CSV.")
        source = (Path(__file__).resolve().parents[1] / "datasets/titanic/data.csv").read_text()
        question = "Predict Titanic survival from age and sex."
        config = {"csv": source, "target": "survived", "features": ["age", "sex"]}
        policy = st.radio("Missing ages", ["Drop rows", "Impute training median"], horizontal=True)
        signature = ("titanic", digest(source), policy)
        if st.button("Train model", type="primary"):
            scenario = ScenarioSpec(uuid4().hex, question, "classify", question, config, question)
            env = ProjectEnv()
            result = run_analysis(env, scenario, ProjectOrchestrator(),
                                  titanic_prediction_model(policy == "Drop rows"), display=False)
            st.session_state.trained = signature, env, result
        show_training(signature)
        return
    upload = st.file_uploader("Dataset", type="csv")
    if upload is None:
        return
    try:
        source = upload.getvalue().decode("utf-8-sig")
        preview = read_csv(source, [])
    except (UnicodeError, ValueError, csv.Error) as exc:
        st.error(f"Could not read the CSV. {exc}")
        return
    st.dataframe(preview.head(8))
    columns = list(preview.columns)
    question = st.text_input("Analysis question", max_chars=1000)
    mode = st.radio("Mode", ["multi", "single"], horizontal=True)
    task = st.selectbox("Task", ["explore", "classify", "regress"])
    time = st.selectbox("Timestamp column", [None, *columns])
    entity = st.selectbox("Repeated entity key", [None, *columns]) if task != "explore" else None
    target = st.selectbox("Prediction target", columns) if task != "explore" else None
    predictors = [key for key in columns if key not in {target, entity, time}]
    features = st.multiselect("Fields available at prediction time", predictors) if target else []
    sensitive = st.multiselect("Categorical columns to anonymize", columns)
    complete = st.multiselect("Drop rows missing these predictors",
                              [key for key in features if key not in sensitive],
                              help="Leave empty to let the agent choose cleaning.") if target else []
    report_missing = st.checkbox("Include missing-value counts in the report")
    units_text = st.text_input("Units as column=unit, separated by commas")
    units = {}
    for entry in filter(str.strip, units_text.split(",")):
        column, separator, unit = entry.partition("=")
        if not separator or column.strip() not in columns or not unit.strip():
            st.error("Enter units using confirmed column names, for example sales=items.")
            return
        units[column.strip()] = unit.strip()
    signature = ("upload", digest(source), question, mode, task, time, entity, target,
                 tuple(features), tuple(sensitive), tuple(complete), units_text, report_missing)
    if not st.button("Run analysis", disabled=not question.strip()):
        show_training(signature)
        return
    if target and not features:
        st.error("Confirm at least one predictor available at prediction time.")
        return
    if time and entity:
        st.error("Choose either a time-based or entity-based split.")
        return
    if task == "explore" and any(term in question.lower() for term in ("forecast", "predict future")):
        st.error("Future forecasting is outside the supported time-series workflow.")
        return
    config = {"csv": source, "target": target, "time": time, "entity": entity,
              "features": features, "sensitive": sensitive, "units": units}
    config["report_missing"] = report_missing
    if complete:
        config["keep_complete"] = complete
    scenario = ScenarioSpec(uuid4().hex, question, task, question, config, question)
    env = ProjectEnv()
    env.reset(scenario)
    if env.state["input_error"]:
        st.error(env.state["input_error"])
        return
    runner = ProjectOrchestrator() if mode == "multi" else build_single()
    try:
        client = BudgetedClient(load_gateway_llm(managed_retries=True), Path("runs/usage.sqlite3"))
    except RuntimeError as exc:
        st.error(str(exc))
        return
    result = run_analysis(env, scenario, runner, client, display=False)
    st.session_state.trained = signature, env, result
    show_training(signature)


def run_analysis(env, scenario, runner, client, *, display=True):
    with st.status("Analyzing CSV", expanded=True) as progress:
        class ProgressClient:
            def chat(self, messages, **kwargs):
                st.write(f"Round {env.state['round']} · {env.stage}")
                return client.chat(messages, **kwargs)

            def wait(self, delay):
                client.wait(delay)

        result = runner.run_episode(env, build_registry(), ProgressClient(), scenario)
        progress.update(label=f"Analysis {env.state['status']}")
    if display:
        show_report(env, result)
    return result


def show_training(signature):
    saved = st.session_state.get("trained")
    if not saved or saved[0] != signature:
        return
    _, env, result = saved
    metrics = env.state["final_metrics"]
    if env.predictor is not None and metrics and env.state["status"] == "approved":
        experiment = env.active("experiment")
        winner = metrics["winner"]
        st.subheader("Try a prediction")
        model_names = {"linear": "Logistic regression" if env.task == "classify" else "Ridge regression",
                       "forest": "Random forest", "baseline": "Baseline"}
        st.caption(f"Selected model: {model_names[winner]} · {len(env.view)} training rows · "
                   f"{metrics['rows']} holdout rows")
        if signature[0] == "titanic":
            st.caption("Model inputs are age and recorded sex. The chart below summarizes training data.")
        if winner == "baseline":
            st.warning("The baseline won validation. Its prediction is constant across inputs.")
        with st.form("new_observation_" + result.scenario_id):
            row = {}
            for name in experiment["features"]:
                observed = env.view[name].dropna()
                if signature[0] == "titanic" and name == "age":
                    row[name] = st.number_input("Age (years)", 0.0, 120.0, 30.0, 1.0)
                elif name in env.numeric:
                    row[name] = st.number_input(name, value=float(observed.median()) if len(observed) else 0.0)
                elif observed.empty:
                    row[name] = float("nan")
                else:
                    row[name] = st.selectbox("Sex" if signature[0] == "titanic" else name, sorted(observed.unique()))
            predict = st.form_submit_button("Predict")
        if predict:
            sample = pd.DataFrame([row])
            prediction = env.predictor.predict(sample)[0]
            if env.target == "survived" and env.task == "classify" and set(env.predictor.classes_) == {"0", "1"}:
                probabilities = dict(zip(env.predictor.classes_, env.predictor.predict_proba(sample)[0]))
                st.metric("Estimated survival probability", f"{probabilities['1']:.1%}")
                st.write("Predicted class", "Survived" if prediction == "1" else "Did not survive")
            else:
                st.metric(f"Predicted {env.target}", str(prediction))
                if env.task == "classify":
                    probabilities = env.predictor.predict_proba(sample)[0]
                    st.write("Class probabilities", dict(zip(env.predictor.classes_, probabilities.tolist())))
        model_file = BytesIO()
        joblib.dump(env.predictor, model_file)
        st.download_button("Download fitted model", model_file.getvalue(),
                           file_name="predictor.joblib", mime="application/octet-stream")
    show_report(env, result)


def show_report(env, result):
    if env.state.get("cleaning_notice"):
        st.warning(env.state["cleaning_notice"])
    st.caption(f"{result.calls} requests · {result.input_tokens + result.output_tokens} input and output tokens")
    if result.fallback_reason:
        st.write(result.fallback_reason)
    report, figures = render_report(env)
    st.markdown(report)
    for artifact_id, figure in figures.items():
        st.plotly_chart(figure, key=artifact_id)
    st.download_button("Download report, charts, and trace", export_bundle(report, figures, result),
                       file_name="analysis.zip", mime="application/zip")


if __name__ == "__main__":
    main()
