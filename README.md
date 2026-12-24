# Магнитная навигация на Mag4D

Задача — восстановить путь по кампусу по последовательности измерений магнитного поля. Карта составлена по шести проходам, один проход выделен для настройки, семь для теста. [Схемы маршрутов](ROUTES.md) показывают, где пути совпадают и где меняется направление движения.

| Метод | Как получается положение |
|---|---|
| NCC | Нормированная корреляция магнитных окон |
| STGRL | Сходство признаков окон, полученных сиамской сетью |
| NCC_FGO | Привязки NCC, инерциальный прогноз ESKF и граф GTSAM |
| STGRL_FGO | Привязки STGRL, тот же прогноз и граф |

В обоих методах случайный лес выбирает три наиболее вероятные ячейки размером 80 × 80 м. Внутри них алгоритм ищет похожее окно длиной 200 отсчётов (около 20 с). В адаптации [STGRL, Luo и др.](https://doi.org/10.1088/1361-6501/ad8cf5) ячейки заменяют классы дорог. Сеть не получает эталонный курс тестового прохода.

Для двух вариантов с графом задаются начальные координаты и курс из эталонной записи. Дальше используются IMU и магнитные привязки. Чтобы оценить вклад сети, сравнивайте NCC со STGRL и отдельно NCC_FGO со STGRL_FGO. [Устройство графа](fgo/README.md) · [Метрики](RESULTS.md)

## Данные

Скачайте [Mag4D с Google Drive](https://drive.google.com/drive/folders/1YgUxenHZjgz9bjAwdhSYjNauoHeONKDN?usp=drive_link). По умолчанию каталог Mag4D лежит рядом с каталогом репозитория. Другой путь можно указать в файле `.env` по образцу [.env.example](.env.example).

- В `mag_datas` и `poses` нужны по 14 CSV из [списка проходов](reference/split.csv).
- В `bags/<полное имя прохода>/` нужны файл DB3 и metadata.yaml для F9, FN, RN, C10, CN, RX и L3. Если в `output/imu` уже есть соответствующие NPY из тех же записей, извлечение пропустит их. Для нового набора укажите пустой каталог через IMU_DIR.
- Фотографии не нужны.

## Запуск на CPU через Docker Compose

Выполняйте из корня репозитория. При ошибке остановитесь на этом шаге.

```powershell
docker compose build study fgo
docker compose run --rm fgo python -m unittest fgo.test_engine -v
docker compose run --rm study
docker compose run --rm study python fusion/extract.py
docker compose run --rm fgo
docker compose run --rm study python study/score.py --with-graph
docker compose run --rm study python study/check.py results
```

Команда study сверяет контрольные суммы CSV, обучает модели с seed 17, 42 и 71 и оценивает NCC и STGRL. После извлечения IMU можно предварительно проверить один проход командой `docker compose run --rm fgo python -m fgo.run --run C10 --seed 71`. Для общей таблицы нужен полный запуск fgo. После повторного обучения пересчитайте граф и общую таблицу.

## Источники

- [Статья о Mag4D](https://arxiv.org/abs/2607.21986) и [страница набора данных](https://mag4d-dataset.github.io/Mag4d-Dataset/).
- [Skog и др.](https://arxiv.org/abs/2602.14181) о локализации по пространственным изменениям поля.
- [Saltus и др.](https://repository.library.noaa.gov/view/noaa/55655) о магнитных картах.
- [GTSAM](https://github.com/borglab/gtsam) и [evo](https://github.com/MichaelGrupp/evo).

Предыдущие эксперименты и черновик отчёта сохранены в ветке `research`.
