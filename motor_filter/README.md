# Компенсация магнитной помехи двигателя

В Mag4D нет синхронных записей токов и оборотов приводов. В демонстрации к измеренному полю добавляется синтетическая помеха. Эталоном служит запись до добавления помехи. Опыт показывает, удаётся ли восстановить исходный сигнал при известной модели помехи. Эффективность на реальном приводе остаётся открытым вопросом.

Многослойный перцептрон предсказывает три компоненты помехи по текущим и предыдущим отсчётам телеметрии. Прогноз вычитается из измерения магнитометра. Для сравнения на тех же окнах обучается линейная модель. Координаты в модель не подаются.

## Демонстрация

Из корня проекта выполните команды после [подготовки Mag4D](../README.md#данные). В качестве рабочего каталога используется доступная для записи папка study/results. Для повторного опыта смените имя demo_01.

```sh
docker compose build study
docker compose run --rm study python -m unittest discover -s motor_filter -v
docker compose run --rm study python motor_filter/compensate.py synthetic --train Mag4D/mag_datas/campus_day_fwd_01.csv --val Mag4D/mag_datas/campus_day_fwd_08.csv --test Mag4D/mag_datas/campus_day_fwd_09.csv --output-dir study/results/demo_01 --seed 42
docker compose run --rm study python motor_filter/compensate.py train --train study/results/demo_01/train.csv --val study/results/demo_01/val.csv --test study/results/demo_01/test.csv --motor-cols motor_current_a motor_speed_rps --window 16 --epochs 50 --seed 42 --model study/results/demo_01/model.pt --report study/results/demo_01/report.json
docker compose run --rm study python motor_filter/compensate.py apply --model study/results/demo_01/model.pt --input study/results/demo_01/test.csv --output study/results/demo_01/corrected.csv --audit study/results/demo_01/audit.csv
docker compose run --rm study python motor_filter/plot_results.py --dir study/results/demo_01 --start 0 --duration 30
```

На компьютере результаты появятся в `output/results/demo_01`. В report.json поле test.pooled.all содержит ошибки всей записи, applied_only — только отсчётов, на которых применена поправка. В audit.csv отмечены заполнение окна, выключенный привод и выход за диапазон обучения.

## Измерения на собственном роботе

При неподвижном корпусе запишите поле при выключенных двигателях, затем при нескольких нагрузках. Синхронизируйте timestamp, Mx, My, Mz и телеметрию каждого привода. Для обучения задайте эталонные столбцы *_ref либо число начальных отсчётов при выключенных двигателях через --off-rows. Второй способ предполагает неизменные положение и ориентацию. Для проверки используйте отдельную запись. Статическую калибровку выполняйте отдельно.

[Разбор модели Толлеса — Лоусона](https://arxiv.org/abs/2212.09899) · [Проверка калибровки на реальных проходах](../NAVIGATION.md#диагностика)
