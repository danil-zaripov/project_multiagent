"""Run paired fixture comparisons with scripted or live model responses."""

import argparse
import logging
import sys
from pathlib import Path

from framework import load_gateway_llm
from framework.runner import run_comparison

from .agents import ProjectOrchestrator, build_single
from .budget import BudgetedClient
from .env import ProjectEnv
from .fake_scripts import fake_model
from .scenarios import SCENARIOS
from .tools import approve_action, build_registry


def fake_multi(scenario, run_index):
    return fake_model(scenario)


def fake_single(scenario, run_index):
    return fake_model(scenario, single=True)


def run(out, k=2, *, live=False):
    if live:
        model = BudgetedClient(load_gateway_llm(managed_retries=True), Path("runs/usage.sqlite3"))

        def live_factory(scenario, run_index):
            return model

        multi_factory = single_factory = live_factory
    else:
        multi_factory, single_factory = fake_multi, fake_single
    return run_comparison(ProjectEnv, build_registry, SCENARIOS, ProjectOrchestrator(approve=approve_action),
                          build_single(), multi_factory, single_factory, out, k,
                          provenance="deepseek" if live else "fakellm")


def run_live(out):
    return run(out, live=True)


def main():
    parser = argparse.ArgumentParser(description="Сравнение агентов команды")
    parser.add_argument("--out", type=Path, default=Path("runs/my_project"),
                        help="каталог результатов (по умолчанию: runs/my_project)")
    parser.add_argument("--k", type=int, default=2,
                        help="число повторов на сценарий в каждом режиме (по умолчанию: 2; для итоговой проверки: 2)")
    parser.add_argument("--live", action="store_true", help="запустить сравнение с моделью вместо FakeLLM")
    args = parser.parse_args()
    if args.k < 2:
        parser.error("для запуска нужны не менее двух повторов; для итоговой проверки задайте --k 2")
    logging.basicConfig(stream=sys.stderr, format="%(message)s")
    logging.getLogger("project_multiagent.progress").setLevel(logging.INFO)
    try:
        run(args.out, args.k, live=args.live)
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
