"""Сверка парных трасс без запуска модели."""

import argparse
from pathlib import Path

from tools.verify_project import MODES, read_traces


def pair_traces(traces):
    episodes = {mode: {} for mode in MODES}
    for mode in MODES:
        for record in traces[mode]:
            scenario = record["scenario_id"]
            repeat = record["run_index"]
            if not isinstance(scenario, str) or not scenario or type(repeat) is not int or repeat < 1:
                raise ValueError(f"{mode}: неверный идентификатор сценария или номер повтора")
            key = scenario, repeat
            if record["mode"] != mode or key in episodes[mode]:
                raise ValueError(f"{mode}: неверный режим или повторная запись {scenario} #{repeat}")
            episodes[mode][key] = record

    missing = episodes["single"].keys() ^ episodes["multi"].keys()
    if missing:
        labels = ", ".join(f"{scenario} #{repeat}" for scenario, repeat in sorted(missing))
        raise ValueError(f"неполные пары: {labels}")
    if not episodes["single"]:
        raise ValueError("в трассах нет эпизодов")
    return {
        key: (single, episodes["multi"][key])
        for key, single in sorted(episodes["single"].items())
    }


def describe_steps(record):
    for step in record["steps"]:
        observation = step["observation"]
        result = observation.get("result")
        details = []
        if "error" in observation:
            details.append("вызов отклонён")
        if isinstance(result, dict):
            if "id" in result:
                details.append(result["id"])
            payload = result.get("payload", {})
            if "gaps" in payload:
                details.append(f"пропуски: {', '.join(payload['gaps']) or 'нет'}")
            if "preserves_gaps" in payload:
                details.append("разрывы сохранены" if payload["preserves_gaps"] else "разрывы заполнены")
            if "decision" in result:
                details.append(result["decision"])
                details.extend(issue["id"] for issue in result.get("issues", []))
        suffix = f" ({'; '.join(details)})" if details else ""
        stage = step.get("stage", step["role"])
        yield f"  {step['step']:>2}. Раунд {step['round']} · {stage} · {step['tool']}{suffix}"


def show_pair(scenario, repeat, pair):
    single, multi = pair
    print(f"{scenario}, повтор {repeat}")
    same_start = single["initial_state"] == multi["initial_state"]
    print(f"Начальное состояние совпадает: {'да' if same_start else 'нет'}")
    print(f"Разность баллов Multi − Single: {multi['score'] - single['score']:+g}")
    for mode, record in zip(MODES, pair):
        status = record["final_state"].get("status", record["summary"])
        print(f"\n{mode.upper()} · {status} · балл {record['score']:g} · вызовов модели {record['calls']}")
        print(f"Раундов: {record['rounds_used']} · нарушений инвариантов: {record['invariant_violations']}")
        if record["fallback_reason"]:
            print(f"Причина остановки: {record['fallback_reason']}")
        for line in describe_steps(record):
            print(line)
        for handoff in record["handoffs"]:
            if handoff["valid"]:
                stage = handoff["payload"].get("stage", "")
                print(f"  Передача {handoff['sender']} → {handoff['recipient']} · {stage}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/v1"), help="каталог с трассами")
    parser.add_argument("--scenario", help="идентификатор сценария из таблицы")
    parser.add_argument("--repeat", type=int, default=1, help="номер повтора выбранного сценария")
    args = parser.parse_args(argv)
    try:
        pairs = pair_traces(read_traces(args.runs))
        if args.scenario:
            key = args.scenario, args.repeat
            if key not in pairs:
                raise ValueError(f"нет пары {args.scenario} #{args.repeat}; запустите команду без --scenario")
            show_pair(*key, pairs[key])
        else:
            print("Сценарий\tПовтор\tSingle\tMulti\tMulti − Single\tНачальное состояние")
            for (scenario, repeat), (single, multi) in pairs.items():
                a, b = single["score"], multi["score"]
                start = "совпало" if single["initial_state"] == multi["initial_state"] else "различается"
                print(f"{scenario}\t{repeat}\t{a:g}\t{b:g}\t{b - a:+g}\t{start}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Ошибка чтения трасс: {error}\n")


if __name__ == "__main__":
    main()
