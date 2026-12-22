# Анализ CSV одним агентом и командой агентов

Проект принимает CSV и вопрос пользователя. Он проверяет данные, строит таблицы и графики, собирает отчёт и при необходимости обучает модель для предсказаний. В `Single` все этапы ведёт один агент. В `Multi` этапы распределены между четырьмя ролями с разными правами. [Концепция](docs/concept.md) · [Задание](задание_проект.md)

## Итоги сравнения

На DeepSeek выполнены четыре сценария по два раза в каждом режиме. `Single` прошёл 8 из 8 эпизодов, `Multi` — 7 из 8. Нарушений инвариантов не было. `FREEZE_REF` указывает на версию, зафиксированную до итогового прогона. Все пять слоёв проверки прошли. [Отчёт](report/REPORT.md) · [FREEZE_REF](report/FREEZE_REF) · [Результаты проверки](report/verify_project.json)

## Запуск без сети

Команды выполняются из корня репозитория. Нужен Python 3.11 или новее.

```bash
python -m pip install -r requirements.txt
python -m pytest tests -v
python -m my_project.run_eval --out runs/offline --k 2
python -m streamlit run my_project/app.py
```

В Streamlit доступны `Class scenarios (offline)` для сценариев проекта и `Titanic survival demo (offline)` для графика выживаемости. В `Train a Titanic survival model (offline)` можно выбрать способ обработки пропусков возраста, обучить модель и получить предсказание по возрасту и полу. Демо использует заранее подготовленные ответы агента и локальные расчёты.

Для анализа своего CSV в Streamlit требуется настроенный шлюз курса. Для `datasets/titanic/data.csv` подходят задача `classify`, цель `survived` и признаки `age` и `sex`. Система сравнивает базовую модель, логистическую регрессию и случайный лес на трёх разбиениях обучающей выборки. После одобрения приложение позволяет запросить предсказание или скачать модель.

## Разбор итоговых трасс

Итоговые трассы и сводка сохранены отдельным архивом для защиты. Команды ниже читают его содержимое после распаковки в `runs/final`. Они работают без вызовов модели.

```bash
python -m tools.inspect_traces --runs runs/final
python -m tools.inspect_traces --runs runs/final --scenario monthly_sales --repeat 1
python tools/verify_project.py --runs runs/final --freeze-ref "$(cat report/FREEZE_REF)" --json
```

Скрипт показывает пары Single и Multi, вызовы инструментов, замечания проверки и причину остановки выбранной пары. `verify_project.py` сверяет метрики с трассами, проверяет фиксацию версии и запускает тесты. [План выступления](docs/slides_outline.md) · [Вопросы к защите](docs/defense_questions.md)

## Воспроизведение серии DeepSeek

Для повторного прогона нужен локальный `.env` по `.env.example` с ключом курса и моделью `deepseek-flash`. Кэш ответов отключён. `LLM_RPM` ограничивает число попыток за 60 секунд с учётом повторов. Команды для Bash сверяют реализацию с зафиксированной версией и сохраняют повторный прогон в `runs/reproduction`.

```bash
FREEZE_REF=$(cat report/FREEZE_REF)
git diff --exit-code "$FREEZE_REF" -- framework/ my_project/ tests/ tools/ docs/concept.md CLAUDE.md &&
  python -m my_project.run_eval --live --out runs/reproduction --k 2 &&
  python tools/verify_project.py --runs runs/reproduction --freeze-ref "$FREEZE_REF" --json
```

[Архивная серия `v1`](runs/v1/eval_summary.json) получена на предыдущей версии с пятью ролями.
