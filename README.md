# Магнитная локализация на Mag4D

**Новый эксперимент** · [ESKF и GTSAM со скользящим окном](fgo/README.md). Объединяет IMU и готовые нейросетевые гипотезы. Дополнительно можно включить прямой фактор магнитной карты и пересмотр гипотез. Результаты этого варианта пока не входят в отчёт.

**[Итоговый отчёт, 4 страницы](report.pdf)** · [Исходный текст XeLaTeX](report.tex)

Для сборки из корня репозитория выполните `xelatex -interaction=nonstopmode -halt-on-error report.tex`. Использованы Times New Roman, русский модуль babel и векторные графики tex/cdf.pdf и tex/tracks.pdf. При замене шрифта проверьте число страниц. Обновить рисунки из сохранённых данных можно командой `python analysis/report_figures.py`. Первый вариант отчёта сохранён отдельно.

**Итоги Docker** · [Графики и пояснения](RESULTS.md) · [Пять графиков в PDF](figures/mag4d_figures.pdf) · [Сводка десяти методов](reference/docker/summary.csv) · [Все три запуска](reference/docker/per_seed.csv)

[Первый отчёт о сопоставлении, без БИНС](tex/initial_study.pdf) · [Результаты](reference/summary.csv) · [Отдельные запуски](reference/per_seed.csv) · [Разбиение](reference/split.csv)

**Расширенная система** описана в [NAVIGATION.md](NAVIGATION.md). Отдельная команда запускает обучение, граф, БИНС, один и три ESKF и расчёт evo. [Сохранённое сравнение фильтров](reference/navigation/summary.csv) относится к одному запуску. [Диагностика помех](motor_filter/README.md) использует отдельный синтетический опыт. Обученные на синтетике веса в навигации не применяются.

Сравниваем нормированную корреляцию NCC и независимую реализацию схемы [STGRL](https://doi.org/10.1088/1361-6501/ad8cf5) при общем Random Forest. Отдельно проверяем обе оценки сходства в фильтре частиц. Код работает на CPU. Данные и обученные веса в Git не входят.

## Повторение

1. Установите Docker с Compose v2 для Linux-контейнеров x86-64. Скачайте [Mag4D](https://mag4d-dataset.github.io/Mag4d-Dataset/). Поместите рядом с каталогом репозитория папку Mag4D с mag_datas и poses. В обеих папках нужны 14 файлов с именами из столбца run в reference/split.csv и расширением .csv. Используйте основную поставку, без v1. Фотографии и bags для локализации не нужны.
2. Откройте терминал в каталоге с compose.yaml. При другом расположении данных создайте здесь файл .env со строкой MAG4D_DIR=D:/tech_task/Mag4D, подставив свой абсолютный путь. Контейнер читает данные в режиме read-only.
3. Выполните команды ниже. Сборка требует интернета. Повторный запуск заменит одноимённые результаты в output. Сохраните нужные результаты отдельно.

```sh
docker compose build study
docker compose run --rm study
```

Для перерасчёта метрик на уже полученных прогнозах выполните `docker compose run --rm study python study/score.py`.

## Как проверить результат

* study/fit.py последовательно обучает три пары с seed 17, 42, 71. Число эпох 16. Правила разделения и окон заданы в STGRL/data.py, архитектура и симметричная контрастивная потеря в STGRL/network.py. Для каждого seed выбирается минимум средней ошибки на F8. Веса и карта попадают в output/models.
* study/predict.py читает у тестового прохода только время и магнитные измерения. Вариант robust центрирует Z внутри окна и пересчитывает норму. NCC и сеть используют общие кандидаты. В вариантах PF используется вся карта с мягким приоритетом ячеек. study/audit.py проверяет доступность ближайшей точки карты.
* study/score.py вызывает evo для каждой траектории отдельно. В output/results ожидаются summary.csv (4 строки по 6718 оценок), per_seed.csv (12 строк), by_run.csv, coverage.csv, timing.csv, versions.csv и tum/. Сравните с reference. Суффикс _sd означает выборочное стандартное отклонение трёх запусков. Оконная MAE здесь равна среднему евклидову расстоянию в метрах. Метрики объединены по отсчётам, длинные проходы имеют больший вес.
* Пример независимой проверки первого прохода без выравнивания (выполнять после основного запуска).

```sh
docker compose run --rm study evo_ape tum study/results/tum/campus_day_fwd_09_ref.tum study/results/tum/campus_day_fwd_09_STGRL_17.tum
docker compose run --rm study evo_rpe tum study/results/tum/campus_day_fwd_09_ref.tum study/results/tum/campus_day_fwd_09_STGRL_17.tum --delta 10 --delta_unit f --all_pairs
```

На исходном запуске RMSE равны 281,400 и 231,499 м. Контрольные таблицы получены на Windows, Python 3.13, CPU. Версии основных библиотек см. reference/versions.csv. Итоги Linux смотрите в reference/docker/. Для STGRL + PF медиана составила 14,95 м в Docker и 15,78 м в Windows. Различия численных библиотек могут влиять на выбор кандидатов. Для экономии памяти в контейнере обучение последовательное. Архивные траектории ESKF исключены из автономной поставки.

## Дополнительный опыт с IMU

Понадобятся также Mag4D/bags/<run>/metadata.yaml и один файл .db3 на проход с темой /livox/imu. Извлечение рассчитано на формат сообщений этой поставки. Кэш output/imu нужно сменить при смене набора данных.

```sh
docker compose run --rm study python -m unittest discover -s real_imu -v
docker compose run --rm study python fusion/extract.py
docker compose run --rm study python real_imu/calibration.py --output-dir calibration --seed 42
```

Сверьте output/calibration с reference/calibration. В metrics.csv сравнивайте run=pooled на общем хвосте. Медиана разности в осях корпуса до 30 или 60 с фиксируется до конца прохода. Нужно 30 совпадений для каждого интервала. В refit_0s/30s/60s модели обучаются на хвостах с 60 с. Для zero остаётся одна начальная поправка, для train_bias добавлено среднее обучающих остатков. В original_model используется обучение на полных записях. Это диагностика с известной позой и одним seed, без реконструкции траектории.
