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

Для одного запуска в команде study.plots оставьте только нужный seed. В `output/main/results/plots/<seed>` сохраняются семь PNG и семистраничный comparison.pdf. На общей схеме у всех методов одинаковый масштаб. На отдельных схемах границы подбираются по методу и эталону. Начало координат для всех линий перенесено в первую точку эталона без подгонки траекторий. Команда study.overview использует все три запуска и сохраняет два сводных PNG в `output/main/results/plots/`.

При повторном запуске скрипт создаёт новую папку, например `71_1`, и выводит её путь. Предыдущие графики сохраняются.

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

В output/main/results/maps сохраняются шесть методов. NCC, NIM и STGRL выбирают координаты конца 20-секундного окна. Варианты с суффиксом FGO передают эти же координаты в общий алгоритм ESKF и GTSAM. Для NCC и STGRL используются сохранённые результаты основного запуска. Оценка проверяет совпадение входных привязок и временных меток. В by_run.csv столбец fixes показывает число принятых привязок.

Для NIM сеть вычисляет ожидаемый модуль поля вдоль шести обучающих проходов. Из этих значений получаются 6500 прогнозных профилей. Кандидатов отбирает тот же случайный лес по трём ячейкам. Затем нормированная корреляция сравнивает измеренный модуль с прогнозными профилями. Так проверяется NIM как источник координат. На этапе точного поиска NIM использует один канал, NCC и STGRL используют также векторные признаки. В отдельном опыте --implicit обозначение NIM_FGO относится к прямому фактору поля.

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

Модель обучается на всех отсчётах шести картографических проходов. Вход — координаты XY в метрах относительно центра карты. Для 96 направлений и длин волн от 4 до 256 м вычисляются синусы и косинусы. Скрытый слой из 64 нейронов с tanh предсказывает модуль поля из столбца |M|. Для каждого seed выбирается эпоха с минимальной MAE на F8. Стандартное отклонение шума приближённо задаётся RMSE на F8 в единицах датчика.

В NIM_FGO граф получает скалярную невязку F(x,y) − |M| и аналитический градиент. Первое измерение соответствует концу первого 20-секундного окна прежних методов. Минимальный интервал между коррекциями — четыре шага. При расстоянии прогноза до обучающей траектории свыше 5 м или скалярной NIS выше 9 граф пропускает измерение. На слабом градиенте поправка мала. При уходе за пределы покрытия инерциальный дрейф может накапливаться. Смещение датчика и высота отдельно не моделируются.

В output/main/results/implicit находятся карты, траектории, summary.csv, by_run.csv с числом принятых поправок и plots. Сравнение включает четыре сохранённые траектории с графом и NIM_FGO. У всех одинаковые IMU и начальные условия. Опыт сравнивает целые системы, поскольку NIM использует одно скалярное измерение, а поиск по отпечаткам — историю трёх компонент и модуля.

## Дополнительный эксперимент M5

Выполняется после основного сравнения. Обе ветви M5 ранжируют всю карту по косинусному сходству, делённому на 0,07, с вычетом половины NIS. Для NCC используются нормированные магнитные окна, для STGRL — признаки сети. Каждый граф ведёт свою траекторию. Одинаковая температура не гарантирует одинаковую калибровку сходства. От исходного поиска отличаются и список кандидатов, и способ ранжирования.

~~~powershell
docker compose run --rm study python study/local_inputs.py
docker compose run --rm fgo python -m fgo.run --soft
docker compose run --rm study python study/score.py --soft
~~~

В output/main/results/soft/summary.csv сравниваются NCC_FGO, STGRL_FGO, NCC_M5 и STGRL_M5. Исходные траектории графа читаются из основного эксперимента. Для двух новых траекторий используются текущие карты и признаки.
