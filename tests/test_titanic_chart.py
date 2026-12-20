import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


def test_titanic_streamlit_demo():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "my_project/app.py"))
    app.run(timeout=20)
    app.checkbox[0].check().run(timeout=20)
    assert not app.exception
    chart, = app.get("plotly_chart")
    spec = json.loads(chart.proto.spec)
    bars, = spec["data"]
    assert bars["type"] == "bar"
    assert dict(zip(bars["x"], bars["y"])) == pytest.approx({"female": 233 / 314, "male": 109 / 577})
    assert spec["layout"]["yaxis"]["tickformat"] == ".0%"


def test_scenario_picker():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "my_project/app.py"))
    app.run(timeout=20)
    app.checkbox[1].check().run(timeout=20)
    for index in range(4):
        app.selectbox[0].select_index(index).run(timeout=20)
        assert not app.exception
        assert app.metric[0].value == "100%"
        assert app.get("plotly_chart")


@pytest.mark.parametrize("policy, rows", [("Drop rows", (573, 141)), ("Impute training median", (712, 179))])
def test_train_and_predict_titanic(policy, rows):
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "my_project/app.py"), default_timeout=30)
    app.run()
    app.checkbox[2].check().run()
    app.radio[0].set_value(policy).run()
    app.button[0].click().run()
    assert not app.exception
    _, env, result = app.session_state["trained"]
    assert result.success and result.invariant_violations == 0
    assert (len(env.view), env.state["final_metrics"]["rows"]) == rows
    assert not set(env.view.index).intersection(env.split["holdout"])
    assert env.view.age.isna().sum() == (0 if policy == "Drop rows" else 139)
    assert list(env.predictor.feature_names_in_) == ["age", "sex"]
    scores = env.state["final_metrics"]["scores"]
    assert scores["linear"] > scores["baseline"]
    estimates = []
    for sex in ["female", "male"]:
        app.number_input[0].set_value(30.0)
        app.selectbox[0].select(sex)
        app.button[1].click().run()
        assert not app.exception
        estimates.append(float(app.metric[0].value.rstrip("%")))
        assert app.session_state["trained"][2].scenario_id == result.scenario_id
    assert 0 < estimates[1] < estimates[0] < 100


def test_upgrade_scenario_can_predict_in_streamlit():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "my_project/app.py"), default_timeout=30)
    app.run()
    app.checkbox[1].check().run()
    app.selectbox[0].select_index(3).run()
    assert not app.exception
    app.number_input[0].set_value(10.0)
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "100%"
    assert app.metric[1].label == "Predicted upgrade"
    assert app.metric[1].value in {"0", "1"}
