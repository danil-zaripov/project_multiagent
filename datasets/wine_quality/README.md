# UCI Wine Quality · красное вино

Физико-химические показатели и сенсорная оценка качества португальского красного вина vinho verde. В наборе 1 599 строк.

## Источник

Cortez, Cerdeira, Almeida, Matos & Reis (2009). [Wine Quality](https://doi.org/10.24432/C56S3T) · [Исходный архив](https://archive.ics.uci.edu/static/public/186/wine+quality.zip) · [Зафиксированный файл](../_sources/wine-quality.zip). SHA-256 `3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4`.

## Лицензия

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Подготовка

`winequality-red.csv` читается с разделителем «точка с запятой» и сохраняется с запятыми. Совпадающие числовые признаки группируются по стабильному ключу без использования целевой оценки `quality`. Все исходные наблюдения сохранены.

Агенту передаются `data.csv` и `task.json`. Эталон используется для оценки.
