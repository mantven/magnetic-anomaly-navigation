"""Plot a labelled motor-compensation recording and audit its skipped windows."""

import argparse
import csv
import json
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from compensate import MAGNETIC, REFERENCE, read_table, unused_outputs, within_motor_bounds, write_rows


STATUSES = ("applied", "warmup", "off", "out_of_range")
STATUS_LABELS = {
    "applied": "Поправка применена",
    "warmup": "Заполнение окна",
    "off": "Двигатели выключены",
    "out_of_range": "Выход за диапазон",
}
COLORS = {
    "applied": "#26724b",
    "warmup": "#7f7298",
    "off": "#5c6e7c",
    "out_of_range": "#b23b37",
}
DELTA = ("dMx", "dMy", "dMz")


def timestamps(table):
    if "timestamp" not in table.fields:
        raise ValueError(f"{table.path}: missing timestamp")
    values = []
    for row_number, row in enumerate(table.rows, start=2):
        try:
            stamp = Decimal(row["timestamp"])
        except InvalidOperation:
            raise ValueError(f"{table.path}: invalid timestamp at row {row_number}") from None
        if not stamp.is_finite() or (values and stamp <= values[-1]):
            raise ValueError(f"{table.path}: timestamp must be finite and increasing at row {row_number}")
        values.append(stamp)
    return values


def check_time_alignment(tables):
    expected = timestamps(tables[0])
    for table in tables[1:]:
        actual = timestamps(table)
        if len(actual) != len(expected):
            raise ValueError(f"{table.path}: row count differs from {tables[0].path}")
        for i, (reference, observed) in enumerate(zip(expected, actual)):
            if reference != observed:
                raise ValueError(f"{table.path}: timestamp at row {i + 2} differs from {tables[0].path}")
    relative = np.array([float(stamp - expected[0]) for stamp in expected])
    if not np.isfinite(relative).all() or np.any(np.diff(relative) <= 0):
        raise ValueError("Timestamps cannot be represented as increasing elapsed seconds")
    return relative


def read_audit(folder):
    raw, corrected, audit = [read_table(folder / name)
                             for name in ("test.csv", "corrected.csv", "audit.csv")]
    time = check_time_alignment([raw, corrected, audit])
    before = raw.numeric(MAGNETIC)
    after = corrected.numeric(MAGNETIC)
    clean = raw.numeric(REFERENCE)
    estimate = audit.numeric(DELTA)
    if "status" not in audit.fields:
        raise ValueError(f"{audit.path}: missing status column")
    status = np.array([row["status"] for row in audit.rows])
    unknown = set(status) - set(STATUSES)
    if unknown:
        raise ValueError(f"{audit.path}: unexpected status values {', '.join(sorted(unknown))}")
    agrees = np.isclose(before - after, estimate, atol=1e-8, rtol=0).all(axis=1)
    if not agrees.all():
        i = int(np.flatnonzero(~agrees)[0])
        raise ValueError(f"{audit.path}: recorded correction disagrees with raw minus corrected at row {i + 2}")
    skipped = status != "applied"
    if np.any(estimate[skipped] != 0) or np.any(before[skipped] != after[skipped]):
        raise ValueError("A skipped row contains a nonzero correction")
    return raw, time, before, after, clean, estimate, status


def plot_axes(path, time, indexes, series, title):
    colors = ("#b04b28", "#2463a1", "#24684e")
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    for channel, ax in enumerate(axes):
        for (label, values, style), color in zip(series, colors):
            ax.plot(time[indexes], values[indexes, channel], label=label, color=color,
                    linestyle=style, linewidth=1.2)
        ax.set_ylabel(MAGNETIC[channel] + ", ед. датчика")
        ax.grid(alpha=0.25)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("Время от начала записи, с")
    fig.suptitle(title)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_overview(path, time, target, residual, status):
    fig, (error_ax, state_ax) = plt.subplots(
        2, 1, figsize=(12, 6), sharex=True, height_ratios=(3, 1), constrained_layout=True
    )
    error_ax.plot(time, np.linalg.norm(target, axis=1), color="#b04b28", label="До фильтра")
    error_ax.plot(time, np.linalg.norm(residual, axis=1), color="#2463a1", label="После фильтра")
    error_ax.set_ylabel("Норма ошибки, ед. датчика")
    error_ax.set_title("Ошибка и состояние фильтра по всей записи")
    error_ax.legend()
    error_ax.grid(alpha=0.25)
    for i, key in enumerate(STATUSES):
        chosen = time[status == key]
        state_ax.scatter(chosen, np.full(len(chosen), i), s=6, marker="|", color=COLORS[key])
    state_ax.set_yticks(range(len(STATUSES)), [STATUS_LABELS[key] for key in STATUSES])
    state_ax.set_xlabel("Время от начала записи, с")
    state_ax.grid(axis="x", alpha=0.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def percent(part, whole):
    return 100 * part / whole if whole else 0.0


def status_rows(target, residual, status):
    raw_squared = np.sum(target**2, axis=1)
    final_squared = np.sum(residual**2, axis=1)
    raw_total, final_total = float(raw_squared.sum()), float(final_squared.sum())
    for name in (*STATUSES, "total"):
        mask = status == name if name != "total" else np.ones(len(status), dtype=bool)
        count = int(mask.sum())
        raw, final = float(raw_squared[mask].sum()), float(final_squared[mask].sum())
        yield {
            "status": name, "samples": count, "samples_pct": percent(count, len(status)),
            "raw_sse": raw, "residual_sse": final, "sse_reduction": raw - final,
            "raw_sse_pct": percent(raw, raw_total), "residual_sse_pct": percent(final, final_total),
        }


def out_of_range_rows(raw, time, status):
    mask = status == "out_of_range"
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for start, stop in boundaries.reshape(-1, 2):
        last = stop - 1
        yield {
            "start_timestamp": raw.rows[start]["timestamp"], "last_timestamp": raw.rows[last]["timestamp"],
            "start_s": time[start], "last_s": time[last], "samples": stop - start,
        }


def analyze_range(path, raw, time, status):
    with path.open(encoding="utf-8-sig") as file:
        report = json.load(file)
    try:
        columns = report["motor_cols"]
        window = report["window"]
        bounds = np.asarray(report["bounds"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{path}: expected motor_cols, window and numeric bounds") from None
    if (not isinstance(columns, list) or not columns
            or not all(isinstance(name, str) for name in columns)
            or type(window) is not int or window < 1
            or bounds.shape != (2, len(columns)) or not np.isfinite(bounds).all()
            or np.any(bounds[0] > bounds[1])):
        raise ValueError(f"{path}: invalid motor_cols, window or bounds")
    telemetry = raw.numeric(columns)
    violations = ~within_motor_bounds(telemetry, bounds)
    any_violation = violations.any(axis=1)
    n = len(telemetry)
    order = np.arange(n)
    # A bad sample can affect windows that end on the same row or up to window - 1 rows later.
    prefix_bad = np.r_[0, np.cumsum(any_violation)]
    bad_in_window = (prefix_bad[order + 1] - prefix_bad[np.maximum(0, order - window + 1)]) > 0
    active = np.any(telemetry != 0, axis=1)
    expected = np.select(
        [order < window - 1, ~active, bad_in_window],
        ["warmup", "off", "out_of_range"], default="applied"
    )
    if not np.array_equal(expected, status):
        i = int(np.flatnonzero(expected != status)[0])
        raise ValueError(f"{path}: audit status at row {i + 2} disagrees with the training range or window")
    rejected = status == "out_of_range"
    prefix_rejected = np.r_[0, np.cumsum(rejected)]
    covering_windows = prefix_rejected[np.minimum(order + window, n)] - prefix_rejected[order]
    samples = [
        {
            "channel": columns[col], "row": int(i + 2), "timestamp": raw.rows[i]["timestamp"],
            "time_s": time[i], "value": telemetry[i, col], "low": bounds[0, col],
            "high": bounds[1, col], "rejected_windows_covering_sample": int(covering_windows[i]),
        }
        for i, col in zip(*np.nonzero(violations))
    ]
    channels = [
        {
            "channel": name, "low": bounds[0, col], "high": bounds[1, col],
            "min_test": telemetry[:, col].min(), "max_test": telemetry[:, col].max(),
            "samples_out_of_range": int(violations[:, col].sum()),
        }
        for col, name in enumerate(columns)
    ]
    rejected_count = int(rejected.sum())
    overview = {
        "window_samples": window, "total_samples": n,
        "unique_samples_out_of_range": int(any_violation.sum()),
        "rejected_windows": rejected_count,
        "rejected_windows_pct_of_all_rows": percent(rejected_count, n),
    }
    return channels, samples, overview


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--start", default=0.0, type=float, help="first displayed second of the recording")
    parser.add_argument("--duration", default=30.0, type=float, help="displayed seconds in the axis plots")
    args = parser.parse_args(argv)
    try:
        if (not all(math.isfinite(x) for x in (args.start, args.duration))
                or args.start < 0 or args.duration <= 0
                or not math.isfinite(args.start + args.duration)):
            raise ValueError("--start must be nonnegative and --duration positive")
        folder = args.output_dir or args.dir / "figures"
        unused_outputs(folder)
        raw, time, before, after, clean, estimate, status = read_audit(args.dir)
        indexes = (time >= args.start) & (time <= args.start + args.duration)
        if indexes.sum() < 2:
            raise ValueError("The chosen time interval must contain at least two samples")
        target, residual = before - clean, after - clean
        report_path = args.dir / "report.json"
        ranges = analyze_range(report_path, raw, time, status) if report_path.exists() else None
        folder.mkdir()
        plot_axes(folder / "field_axes.png", time, indexes,
                  [("До фильтра", before, "-"), ("После фильтра", after, "-"),
                   ("Эталон", clean, "--")],
                  "Магнитное поле по трём осям")
        plot_axes(folder / "interference_axes.png", time, indexes,
                  [("Измерение минус эталон", target, "-"), ("Оценка помехи", estimate, "--"),
                   ("Остаток", residual, "-")],
                  "Магнитная помеха и остаток после вычитания")
        plot_overview(folder / "overview.png", time, target, residual, status)
        summary = list(status_rows(target, residual, status))
        write_rows(folder / "status_sse.csv", list(summary[0]), summary)
        write_rows(folder / "out_of_range.csv",
                   ("start_timestamp", "last_timestamp", "start_s", "last_s", "samples"),
                   out_of_range_rows(raw, time, status))
        if ranges is not None:
            channels, samples, overview = ranges
            write_rows(folder / "range_channels.csv", list(channels[0]), channels)
            write_rows(folder / "range_samples.csv",
                       ("channel", "row", "timestamp", "time_s", "value", "low", "high",
                        "rejected_windows_covering_sample"), samples)
            write_rows(folder / "range_summary.csv", list(overview), [overview])
            print(json.dumps(overview, indent=2))
        print(f"Plots and audits saved to {folder}")
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
