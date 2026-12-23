"""Aggregate navigation metrics shared by the bank and single ESKF."""

import csv
import math
from pathlib import Path
from statistics import mean, stdev


NAVIGATION = Path(__file__).resolve().parents[1] / "navigation"
SEEDS = (17, 42, 71)
BANK_MODES = ("warm", "cold", "warm_exclusive", "cold_exclusive")
SINGLE_MODES = ("warm", "cold")
COMMON_FIELDS = {
    "mean_abs_m": "mae",
    "median_m": "median",
    "p95_m": "p95",
    "within10_pct": "hit10",
}


def read_modes(path, modes, match_field, match_value, fields):
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = [row for row in csv.DictReader(file) if row[match_field] == match_value]
    result = {}
    for mode in modes:
        selected = [row for row in rows if row["mode"] == mode]
        if len(selected) != 1:
            raise ValueError(f"{path}: expected one {mode} row, found {len(selected)}")
        row = selected[0]
        n = int(row["n"])
        values = {name: float(row[source]) for name, source in fields.items()}
        if n <= 0 or not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"{path}: invalid sample count or metric for {mode}")
        result[mode] = (n, values)
    return result


def main():
    groups = {(method, mode): [] for method, modes in
              (("bank", BANK_MODES), ("single", SINGLE_MODES)) for mode in modes}
    evo_fields = {name: name for name in COMMON_FIELDS}
    for seed in SEEDS:
        folder = NAVIGATION / str(seed)
        bank = read_modes(folder / "bank_evo.csv", BANK_MODES, "run", "all", evo_fields)
        single = read_modes(
            folder / "bank" / "summary.csv", SINGLE_MODES, "method", "single", COMMON_FIELDS
        )
        for method, modes in (("bank", bank), ("single", single)):
            for mode, value in modes.items():
                groups[method, mode].append(value)

    sample_counts = {n for runs in groups.values() for n, _ in runs}
    if len(sample_counts) != 1:
        raise ValueError(f"Expected equal pooled sample counts, found {sorted(sample_counts)}")
    (n,) = sample_counts
    rows = []
    for (method, mode), runs in groups.items():
        row = dict(method=method, mode=mode, n=n, seeds=len(runs))
        for metric in COMMON_FIELDS:
            values = [metrics[metric] for _, metrics in runs]
            row[f"{metric}_mean"] = mean(values)
            row[f"{metric}_sd"] = stdev(values)
        rows.append(row)

    with (NAVIGATION / "aggregate.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
