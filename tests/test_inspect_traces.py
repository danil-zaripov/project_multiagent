import json

import pytest

from tools.inspect_traces import main, pair_traces


@pytest.fixture
def trace_pair(tmp_path):
    pair = {}
    for mode in ("single", "multi"):
        failed = mode == "multi"
        pair[mode] = [{
            "mode": mode,
            "scenario_id": "monthly_sales",
            "run_index": 1,
            "initial_state": {"input_hash": "sales"},
            "final_state": {"status": "unapproved" if failed else "approved"},
            "summary": "",
            "score": 0.0 if failed else 1.0,
            "calls": 3,
            "rounds_used": 2 if failed else 1,
            "invariant_violations": 0,
            "fallback_reason": "review round limit reached" if failed else "",
            "steps": [{
                "step": 1, "round": 1, "stage": "analysis", "role": "analyst", "tool": "plot",
                "observation": {"result": {"id": "chart.v1", "payload": {"preserves_gaps": not failed}}},
            }],
            "handoffs": [],
        }]
        mode_dir = tmp_path / mode
        mode_dir.mkdir()
        (mode_dir / "traces.jsonl").write_text(json.dumps(pair[mode][0]) + "\n", encoding="utf-8")
    return tmp_path, pair


def test_table_and_pair_show_the_stopped_episode(trace_pair, capsys):
    runs, _ = trace_pair
    main(["--runs", str(runs)])
    assert "monthly_sales\t1\t1\t0\t-1\tсовпало" in capsys.readouterr().out

    main(["--runs", str(runs), "--scenario", "monthly_sales", "--repeat", "1"])
    detail = capsys.readouterr().out
    assert "Начальное состояние совпадает: да" in detail
    assert "разрывы сохранены" in detail
    assert "разрывы заполнены" in detail
    assert "review round limit reached" in detail


def test_rejects_duplicate_and_unpaired_rows(trace_pair):
    _, pair = trace_pair
    with pytest.raises(ValueError, match="повторная запись"):
        pair_traces({**pair, "multi": pair["multi"] * 2})
    with pytest.raises(ValueError, match="неполные пары"):
        pair_traces({**pair, "multi": []})
