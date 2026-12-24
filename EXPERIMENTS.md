# Дополнительные эксперименты

Здесь основной запуск означает прежнюю серию из шести вариантов. После обучения моделей и извлечения IMU выполните

~~~powershell
docker compose run --rm fgo
docker compose run --rm study python study/score.py --with-graph
docker compose run --rm study python study/check.py results
~~~

## Графики evo для каждого прохода

После расчёта метрик с `--with-graph` выполните из корня проекта

```powershell
docker compose build study
docker compose run --rm study python -m study.plots --seed 17 42 71
docker compose run --rm study python -m study.overview
```

Для одного запуска в команде study.plots оставьте одно из чисел 17, 42 или 71. В `output/main/results/plots/<seed>` сохраняются семь PNG и семистраничный comparison.pdf. На общей схеме у всех методов одинаковый масштаб. На отдельных схемах границы подбираются по методу и эталону. Начало координат для всех линий перенесено в первую точку эталона без подгонки траекторий. Команда study.overview использует все три запуска и сохраняет два сводных PNG в `output/main/results/plots/`.

При повторном запуске программа создаёт новую папку, например `71_1`, и выводит её путь. Предыдущие графики сохраняются.

Нижние графики показывают долю ошибок, не превышающих значение по горизонтальной оси. До 1 м шкала линейная, дальше логарифмическая. При заданном пороге выше расположена кривая метода с большей долей попаданий.

## Повторный расчёт по сохранённым моделям

Если предыдущий запуск сохранил NCC_PF и STGRL_PF в файлах NPZ, сразу пересчитайте четыре графа. Для более ранних файлов после сборки образов сначала выполните docker compose run --rm study python study/predict.py.

~~~powershell
docker compose build study fgo
docker compose run --rm fgo
docker compose run --rm study python study/score.py --with-graph
docker compose run --rm study python study/check.py results
docker compose run --rm study python -m study.overview
docker compose run --rm study python -m study.plots --seed 71
~~~

## Сравнение трёх карт с графом и без него

После основного запуска и обучения карт командой study/implicit.py выполните

~~~powershell
docker compose build study fgo
docker compose run --rm study python study/maps.py
docker compose run --rm fgo python -m fgo.run --maps
docker compose run --rm study python study/score.py --maps
docker compose run --rm study python study/check.py maps
docker compose run --rm study python -m study.plots --maps --seed 17 42 71
~~~

В output/main/results/maps сохраняются результаты шести методов. NCC, NIM и STGRL выбирают координаты конца 20-секундного окна. Варианты с суффиксом FGO передают эти же координаты в общий алгоритм ESKF и GTSAM. Для NCC и STGRL используются сохранённые результаты основного запуска. Оценка проверяет совпадение входных привязок и временных меток. В by_run.csv столбец fixes показывает число принятых привязок.

Сеть предсказывает модуль поля вдоль шести обучающих проходов. Получаем 6500 окон. Случайный лес отбирает три ячейки. Внутри них ищем окно с наибольшей корреляцией между измеренным и предсказанным модулем. В этом опыте NIM использует только модуль, а NCC и STGRL также учитывают направление поля.

## Непрерывная магнитная карта (NIM)

После основного эксперимента выполните из корня проекта

~~~powershell
docker compose build study fgo
docker compose run --rm fgo python -m unittest fgo.test_engine -v
docker compose run --rm study python study/implicit.py
docker compose run --rm fgo python -m fgo.run --implicit
docker compose run --rm study python study/score.py --implicit
docker compose run --rm study python -m study.plots --implicit --seed 71
~~~

Модель обучается на всех отсчётах шести картографических проходов. Вход — координаты XY в метрах относительно центра карты. Для 96 направлений и длин волн от 4 до 256 м вычисляются синусы и косинусы. Скрытый слой из 64 нейронов с tanh предсказывает модуль поля из столбца |M|. В каждом запуске сохраняем модель с наименьшей средней абсолютной ошибкой на F8. Уровень шума оцениваем по среднеквадратической ошибке на F8.

В варианте --implicit граф использует разность между предсказанным и измеренным модулем поля и градиент карты. Первая оценка доступна через 20 с. Между поправками проходит минимум 4 с. Поправку пропускаем, если до ближайшего обучающего пути больше 5 м или нормированный квадрат невязки превышает 9. Там, где поле почти не меняется, трудно определить положение по модулю. Высоту и смещение магнитометра отдельно не учитываем.

В output/main/results/implicit сохраняются карты, траектории, таблицы и рисунки. В этом опыте NIM_FGO получает одно значение модуля, остальные четыре варианта используют измерения за 20 секунд. Поэтому здесь одновременно меняются и способ поиска, и объём данных.

## Дополнительный эксперимент M5

В M5 для каждой точки карты считаем косинус угла между векторами признаков, делим на 0,07 и вычитаем половину [нормированного квадрата невязки](fgo/README.md). Выбираем наибольшее значение. Так точка получает меньшую оценку, если она далеко от прогноза. У NCC признаками служат нормированные измерения, у STGRL — выходы сети. Масштаб оценок двух методов может различаться.

~~~powershell
docker compose run --rm study python study/local_inputs.py
docker compose run --rm fgo python -m fgo.run --soft
docker compose run --rm study python study/score.py --soft
~~~

В output/main/results/soft/summary.csv сравниваются NCC_FGO, STGRL_FGO, NCC_M5 и STGRL_M5. Исходные траектории графа читаются из основного эксперимента. Для двух новых траекторий используются текущие карты и признаки.
