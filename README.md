# Магнитная навигация на открытом воздухе

Можно ли определить, где находится робот, если он второй раз проходит по той же дороге? В этом эксперименте карта строится по шести записям Mag4D. На семи других записях алгоритм каждую секунду ищет участок карты, похожий на последние 20 секунд измерений магнитометра.

[Маршруты и разбиение](ROUTES.md) · [Результаты по проходам](RESULTS.md) · [Исходные данные на Google Drive](https://drive.google.com/drive/folders/1YgUxenHZjgz9bjAwdhSYjNauoHeONKDN?usp=drive_link)

## Что сравнивается

В обоих вариантах случайный лес оценивает вероятности ячеек карты размером 80 × 80 м. Для точного поиска используются нормированная корреляция (NCC) или сиамская сеть с Transformer Encoder. Сеть реализована по описанию [STGRL, Luo и др.](https://doi.org/10.1088/1361-6501/ad8cf5). Вместо классов дорог используются ячейки. Углы из эталонной траектории не подаются в сеть. Отдельно проверяется влияние фильтра частиц (PF).

| Сопоставление с PF | Средняя ошибка, м | Медиана, м | APE RMSE, м |
|---|---:|---:|---:|
| NCC | 115,67 ± 4,76 | 32,59 ± 5,85 | 186,67 ± 4,81 |
| STGRL | 95,19 ± 6,11 | 14,95 ± 0,49 | 165,02 ± 8,34 |

Средняя ошибка снизилась на 17,7 %. На отдельных участках алгоритм выбирает похожий магнитный профиль в другой части кампуса. Поэтому даже при медиане 14,95 м средняя ошибка достигает 95,19 м. В таблице приведены среднее и выборочное стандартное отклонение трёх запусков по 6 718 оценок.

![Медиана и APE по семи тестовым проходам](figures/pass_errors.png)

## Данные

Скачайте папки `mag_datas` и `poses` из [основной поставки Mag4D](https://drive.google.com/drive/folders/1YgUxenHZjgz9bjAwdhSYjNauoHeONKDN?usp=drive_link). В каждой нужны 14 файлов из [списка проходов](reference/split.csv) с расширением `.csv`. Для этого опыта достаточно 28 CSV. Фотографии и записи ROS 2 не требуются.

```text
рабочий каталог/
├── Mag4D/
│   ├── mag_datas/campus_day_fwd_01.csv
│   ├── poses/campus_day_fwd_01.csv
│   └── …
└── magnetic-anomaly-navigation/
    └── compose.yaml
```

Если данные находятся в другом месте, скопируйте [.env.example](.env.example) в `.env` рядом с compose.yaml и задайте `MAG4D_DIR` абсолютным путём к папке Mag4D. Docker подключает её только для чтения.

## Запуск

Нужны Docker Compose v2 и Linux-контейнеры x86-64. Расчёт идёт на CPU. Команды выполняются из каталога с compose.yaml. При повторном запуске файлы с теми же именами в output/models и output/results заменяются.

```sh
docker compose build study
docker compose run --rm study python study/check.py inputs
docker compose run --rm study
docker compose run --rm study python study/check.py results
```

Первая проверка сверяет [SHA-256 входных CSV](study/mag4d.sha256). Затем контейнер обучает модели с seed 17, 42 и 71, строит траектории и считает ошибки через [evo](https://github.com/MichaelGrupp/evo). Последняя команда проверяет число оценок и расчёт среднего и разброса. Она выводит отклонения от [контрольного запуска](reference/docker/study_summary.csv). Расхождение с архивом само по себе не останавливает проверку.

Итоговые таблицы — `output/results/summary.csv`, `per_seed.csv` и `by_run.csv`. Траектории в формате TUM лежат в `output/results/tum/`. Чтобы пересчитать метрики по готовым прогнозам, выполните `docker compose run --rm study python study/score.py`.

## Дополнительные эксперименты

- [Инерциальная навигация](NAVIGATION.md) — один и три ESKF. [Два режима](NAVIGATION.md#откуда-берутся-начальные-координаты-и-курс) различаются тем, получает ли робот начальные координаты и курс или определяет их по магнитной карте. Для извлечения IMU нужны записи ROS 2.
- [Факторный граф GTSAM](fgo/README.md) и [отбор магнитных привязок](fgo/ANCHORS.md) — опыты с одним seed.
- [Помехи двигателя](motor_filter/README.md) — отдельная проверка на синтетической помехе.

## Статьи и материалы

- [Nayak, Ju, Kim. Mag4D-SLAM Dataset](https://arxiv.org/abs/2607.21986) и [страница датасета](https://mag4d-dataset.github.io/Mag4d-Dataset/) — датчики, маршруты и получение эталонных поз.
- [Luo и др. STGRL](https://doi.org/10.1088/1361-6501/ad8cf5) — двухэтапная локализация по магнитным последовательностям.
- [Skog и др. Magnetic-Field-Based Localization Using Spatial Field Variations](https://arxiv.org/abs/2602.14181) — модели измерений и методы фильтрации.
- [Saltus и др. Magnetic Maps and Models for Alternative Navigation](https://repository.library.noaa.gov/view/noaa/55655) — геомагнитные карты.
- [Gnadt и др. Derivation and Extensions of the Tolles–Lawson Model](https://arxiv.org/abs/2212.09899) — компенсация помех носителя.

Отчёт в работе. [PDF](report.pdf) и [исходник XeLaTeX](report.tex) относятся к черновой версии. Актуальные численные результаты приведены в [таблицах экспериментов](RESULTS.md).
