# Анализ CSV одним агентом и командой агентов

Проект принимает CSV и вопрос пользователя. Он проверяет данные, строит таблицы и графики, собирает отчёт и при необходимости обучает модель для предсказаний. В режиме `Single` все этапы ведёт один агент. В `Multi` этапы распределены между четырьмя ролями с разными правами. Архивная серия `v1` получена на версии с пятью ролями. [Концепция](docs/concept.md) · [Задание](задание_проект.md)

## Запуск без сети

Команды выполняются из корня репозитория. Нужен Python 3.11 или новее.

```bash
python -m pip install -r requirements.txt
python -m pytest tests -v
python -m my_project.run_eval --out runs/offline --k 2
python -m streamlit run my_project/app.py
```

В Streamlit можно выбрать `Class scenarios (offline)` для одного из четырёх сценариев или `Titanic survival demo (offline)` для графика выживаемости. В `Train a Titanic survival model (offline)` выберите, как обработать пропуски возраста, обучите модель и задайте возраст и пол для предсказания. Демо использует заранее подготовленные ответы агента и локальные расчёты.

Для анализа своего CSV снимите отметки демо и настройте шлюз курса. Для `datasets/titanic/data.csv` можно выбрать задачу `classify`, цель `survived` и признаки `age` и `sex`. Система сравнивает базовую модель, логистическую регрессию и случайный лес на трёх разбиениях обучающей выборки. После одобрения приложение позволяет запросить предсказание или скачать модель.

## Разбор сохранённых прогонов

```bash
python -m tools.inspect_traces --runs runs/v1
python -m tools.inspect_traces --runs runs/v1 --scenario monthly_sales --repeat 1
python tools/verify_project.py --runs runs/v1 --json
```

Первая команда сводит пары `Single` и `Multi`. Вторая показывает действия, передачу между ролями, замечания проверки и причину остановки выбранной пары. Третья сверяет трассы и метрики, запускает тесты и проверяет фиксацию версии. Она работает автономно. [Отчёт по опубликованной серии](report/REPORT.md) · [Подготовка к защите](docs/defense_questions.md)

## Итоговый прогон с DeepSeek

Настройте локальный `.env` по `.env.example`. Укажите адрес шлюза курса, ключ и `LLM_MODEL=deepseek-flash`. Клиент отключает кэш ответов. `LLM_RPM` задаёт общий предел попыток за 60 секунд, включая повторы.

Зафиксируйте концепцию, код, сценарии и тесты коммитом. Сохраните его хэш в `report/FREEZE_REF` **до** запуска. Команды для Bash:

```bash
FREEZE_REF=$(cat report/FREEZE_REF)
git diff --exit-code "$FREEZE_REF" -- framework/ my_project/ tests/ tools/ docs/concept.md CLAUDE.md
python -m my_project.run_eval --live --out runs/final --k 2
python tools/verify_project.py --runs runs/final --freeze-ref "$FREEZE_REF" --json > report/verify_project.json
```

Проверьте поле `ok` в отчёте. Сохраните отдельно обе трассы и `eval_summary.json` для защиты. Для анализа финальных трасс передайте скрипту `--runs runs/final`.
