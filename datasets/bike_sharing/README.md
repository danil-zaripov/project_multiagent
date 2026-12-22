# UCI Bike Sharing

Дневные наблюдения Capital Bikeshare. `cnt` — суммарное число аренд за день. Коды сезонов UCI — 1 для весны, 2 для лета, 3 для осени и 4 для зимы. В наборе 731 строка.

## Источник

Fanaee-T & Gama (2013). [Bike Sharing](https://doi.org/10.24432/C5W894) · [Исходный архив](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip) · [Зафиксированный файл](../_sources/bike-sharing.zip). SHA-256 `b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401`.

## Лицензия

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Подготовка

Используется `day.csv` из официального выпуска. Сохранены все исходные строки и поля. Задача описательная. Поля `casual` и `registered` входят в сумму `cnt`, поэтому при прогнозировании общего числа аренд их использование привело бы к утечке целевого значения.

Агенту передаются `data.csv` и `task.json`. Эталон используется для оценки.
