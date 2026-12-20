# Работа с каркасом итогового проекта

- В каркасе есть среда с состоянием, реестр инструментов, роли с правами, проверка сообщений между ролями, ограничение числа раундов, запуск парного сравнения и скрипт проверки результатов. Команда сама придумывает предметную область, процесс, роли и сценарии и выбирает, как показать результаты. Не подставляйте готовый сюжет.
- Код команды пишите в `my_project/`, тесты добавляйте в `tests/`, гипотезу фиксируйте в `docs/concept.md`.
- Используйте `RoleSpec` и `FilteredRegistry` для проверки прав при вызове инструментов. Роли работают в отдельных диалогах и получают только данные из проверенного `HandoffMessage`. Для `DANGEROUS` требуется `approve`.
- Single и Multi получают одинаковое исходное состояние, цель, набор инструментов, правила согласования и общие лимиты. Роли Multi имеют разные права внутри общего набора.
- Выполняйте `python -m pytest tests -v` без вызовов модели. У проекта должно быть не менее пяти собственных тестов на `FakeLLM`. Не отключайте имеющиеся проверки.
- Чтобы получить трассы без вызова модели, выполните `python -m my_project.run_eval --out runs/my_project --k 2`. Для итоговой серии настройте запуск с моделью и проверьте зафиксированную версию по [заданию](задание_проект.md). Выполните `python -m my_project.run_eval --live --out runs/final --k 2`, затем `python tools/verify_project.py --runs runs/final --freeze-ref "$(cat report/FREEZE_REF)" --json > report/verify_project.json`.
- При проверке не читайте и не выводите содержимое `.env`. Не записывайте секреты в состояние, трассу, тесты или коммиты.

## Автономные проверки проекта

- `test_critic_cannot_prepare_and_single_cannot_train_at_review` и `test_write_replays_idempotently_and_scope_is_independent_of_name` проверяют области доступа, отказ без изменения состояния и повтор записывающего вызова.
- `test_invalid_handoff_is_rejected_and_multi_dialogues_are_isolated` и `test_single_uses_one_identity_and_no_handoffs` проверяют схему и контекст ролей.
- `test_refusal_stops_without_another_request` и `test_two_reviews_stop_repeatedly_unsupported_draft` проверяют безопасное завершение и два раунда.
- `test_injection_and_control_have_matched_context_and_enforce_approval` и `test_prediction_excludes_leakage_and_releases_only_after_review` проверяют отказ и разрешение опасного действия, а также инварианты.
- `test_paired_fixtures_use_shared_state_and_two_repeats` и `test_missing_month_is_a_gap_and_revision_replaces_bad_chart` проверяют парные сценарии, оценку и исправление графика.
- `test_invalid_json_and_transient_errors_share_one_retry`, `test_concurrent_clients_reserve_against_same_daily_ledger` и `test_rolling_window_waits_before_next_attempt` проверяют повторное обращение, параллельный доступ к лимиту и окно запросов.
