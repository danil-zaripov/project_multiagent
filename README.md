# Итоговый проект. Свободная мультиагентная система

Проект сравнивает команду из пяти специализированных агентов и одного универсального агента на задачах анализа CSV. Роли и их права описаны в [концепции](docs/concept.md). Требования, порядок работы и список материалов к защите приведены в [задании](задание_проект.md).

| Каталог или файл | Назначение |
| --- | --- |
| `framework/` | Среда, инструменты, передача данных между ролями и запуск парного сравнения. |
| `my_project/` | Заготовка для кода команды. Заполните места `TODO`. |
| `tests/` | Автономные проверки каркаса. Добавьте тесты собственной реализации. |
| `tools/verify_project.py` | Скрипт проверки проекта и результатов сравнения. |
| `examples/` | Шаблоны [концепции](examples/concept_template.md), [слайдов](examples/slides_outline_template.md) и [критерии защиты](examples/defense_rubric.md). |
| `задание_проект.md` | Требования, порядок работы, сдача и защита. |

## Запуск своего проекта

Нужен Python 3.11 или новее. Выполняйте команды из `project_multiagent/`:

```bash
python -m pip install -r requirements.txt
python -m pytest tests -v
```

Тесты каркаса проходят без заполнения `my_project/`. Прежде чем запускать следующую команду, заполните `my_project/`, в том числе сценарии и подставные ответы `FakeLLM`:

```bash
python -m my_project.run_eval --out runs/my_project --k 2
```

Скрипт сохраняет трассы в `runs/my_project/single/traces.jsonl` и `runs/my_project/multi/traces.jsonl`, а сводку в `runs/my_project/eval_summary.json`. Способ просмотра трасс команда выбирает сама. Подставные ответы подходят для отладки, но не заменяют итоговую серию.

## Запуск с моделью DeepSeek

Разместите проект рядом с `desk` в `asbiz-seminars/seminars` и установите зависимости курса. Настройте `LLM_BASE_URL`, `LLM_API_KEY` и `LLM_MODEL=deepseek-flash` в окружении или локальном `.env`. Не выводите значения и не добавляйте `.env` в Git. Адаптер отключает кэш ответов (`cache=False`). Если пакет `desk` не установлен в окружении, добавьте его родительский каталог в `PYTHONPATH`, как в задании.

`LLM_RPM` задаёт общий лимит попыток за скользящие 60 секунд для CLI и Streamlit, включая повторы. Положительное значение применяется напрямую. При `0` или отсутствии переменной действует лимит 9. Переменная окружения имеет приоритет над `.env`.

Зафиксируйте концепцию, код, сценарии и тесты по [заданию](задание_проект.md) и сохраните хэш коммита в `report/FREEZE_REF`. После проверки `git diff`, описанной в задании, запустите итоговое сравнение и проверьте результаты:

```bash
FREEZE_REF=$(<report/FREEZE_REF)
python -m my_project.run_eval --live --out runs/final --k 2
python tools/verify_project.py --runs runs/final --freeze-ref "$FREEZE_REF" --json > report/verify_project.json
```

Скрипт сам не обращается к модели; тесты команды должны работать без сети. Счётчик включает тесты каркаса и не подтверждает, что команда добавила пять собственных тестов и использовала в них `FakeLLM`. В слое `architecture_and_freeze` значение `freeze: see_issues` отсылает к замечаниям всего слоя, в том числе к проверкам ролей и сообщений. Проверка коммита сопоставляет только концепцию; проверяйте неизменность кода и тестов отдельно через `git diff`.

## CSV analysis project

Install the dependencies and use the offline fixture comparison to create paired traces and a summary.

```bash
python -m pip install -r requirements.txt
python -m pytest tests -v
python -m my_project.run_eval --out runs/my_project --k 2
```

Open the results in `runs/my_project/eval_summary.json` and the two `traces.jsonl` files. Launch the app from the repository root.

```bash
python -m streamlit run my_project/app.py
```

Select **Class scenarios (offline)** to run any of the four scenarios, or **Titanic survival demo (offline)** for the passenger chart. Both use scripted tool choices and calculate results locally. For passenger predictions, select **Train a Titanic survival model (offline)**. Choose whether to drop missing ages or impute them, click **Train model**, enter age and sex, and click **Predict**. The app compares a baseline, logistic regression and a random forest on three training folds. It keeps the winning fitted pipeline in the current Streamlit session.

Leave all demos unchecked to upload a CSV and use the configured course gateway. For the bundled `datasets/titanic/data.csv`, select `classify`, target `survived`, predictors `age` and `sex`. Select `age` under **Drop rows missing these predictors** to require complete ages. Row filters apply within fixed partitions. Holdout metrics then describe only passengers who meet the filter.

The ML engineer selects predictors through `validate_features`. The runner passes the validated artifact to `run_experiment`, compares models using training folds, and fits the winner on the training partition after approval. **Predict** uses this fitted pipeline. **Download fitted model** saves it as `predictor.joblib`. Use a matching scikit-learn environment and load only trusted files. Supply a pandas DataFrame with the columns in `predictor.feature_names_in_` and the same feature types used during training. Apply any custom missing markers and row filters before prediction.

To include missing-value counts, request them in the question or select **Include missing-value counts in the report**. Counts describe the prepared working data.

In both modes, Python builds the report from current evidence and runs mandatory checks through the reviewer role. A failed check can trigger a second round. The checks verify evidence links, charts and model constraints. They cannot establish that the chosen analysis answers every free-form question. Set `model_reports=True` on either runner to test the older model-written report and review workflow.

Follow the assignment's freeze and live-run procedure to collect empirical results. The offline fixture traces use scripted model decisions.
