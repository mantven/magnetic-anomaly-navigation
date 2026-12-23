"""Compare startup magnetic bias estimates on the same held-out route tails."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if __package__:
    from . import experiment
else:
    import experiment


STARTUP_SECONDS = (30, 60)
MIN_CALIBRATION_ROWS = 30
TAIL_START = 60


def startup_biases(target, elapsed):
    """Use only magnetic reference matches strictly before each cutoff."""
    reference_valid = np.isfinite(target).all(axis=1)
    biases = {}
    counts = {}
    for seconds in STARTUP_SECONDS:
        selected = reference_valid & (elapsed < seconds)
        counts[seconds] = int(selected.sum())
        biases[seconds] = (
            np.median(target[selected], axis=0)
            if counts[seconds] >= MIN_CALIBRATION_ROWS else None
        )
    return biases, counts


def common_tails(data, timestamps):
    """Build identical tails for the original fit and all recalibration modes."""
    tail_data = {seconds: {} for seconds in (0, *STARTUP_SECONDS)}
    coverage = []
    for key, run in data.items():
        elapsed = timestamps[key] - timestamps[key][0]
        biases, counts = startup_biases(run.y, elapsed)
        tail = elapsed >= TAIL_START
        candidates = int((tail & run.valid).sum())
        enough = all(value is not None for value in biases.values())
        retained = tail if enough else np.zeros_like(tail)
        status = "included"
        if not enough:
            status = "insufficient_startup_matches"
        elif not candidates:
            status = "no_matched_tail_rows"
        split = "test"
        if key in experiment.TRAIN:
            split = "train"
        elif key == experiment.VALIDATION:
            split = "validation"
        coverage_row = dict(
            run=key, split=split, status=status,
            matched_tail_candidates=candidates,
            matched_tail_used=candidates if enough else 0,
        )
        for seconds, estimated_bias in biases.items():
            coverage_row[f"matches_before_{seconds}s"] = counts[seconds]
            for index, axis in enumerate("xyz"):
                coverage_row[f"bias_{seconds}s_{axis}"] = (
                    float(estimated_bias[index]) if estimated_bias is not None else None
                )
        coverage.append(coverage_row)

        biases[0] = np.zeros(3)
        for seconds, bias in biases.items():
            target = np.full_like(run.y, np.nan)
            if enough:
                target[retained] = run.y[retained] - bias
            tail_data[seconds][key] = SimpleNamespace(
                x=run.x, y=target, valid=run.valid & retained,
                imu_valid=run.imu_valid & retained,
            )
    return tail_data, coverage


def evaluate(data, original_fit):
    predictions = experiment.predict(data, *original_fit)
    return experiment.metrics(data, predictions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--radius", type=float, default=2.0)
    parser.add_argument("--max-angle", type=float, default=25.0)
    parser.add_argument("--min-sources", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not np.isfinite(args.radius) or args.radius <= 0 or not 0 <= args.max_angle <= 180:
        parser.error("--radius must be finite and positive, and --max-angle in [0, 180]")
    if not 1 <= args.min_sources < len(experiment.TRAIN):
        parser.error(f"--min-sources must be in [1, {len(experiment.TRAIN) - 1}]")
    if args.epochs < 1 or not 0 <= args.seed < 2**32:
        parser.error("--epochs must be positive, and --seed in [0, 2**32)")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    original, _ = experiment.prepare(args)
    timestamps = {key: experiment.load(key).t for key in original}
    tails, coverage = common_tails(original, timestamps)
    experiment.write_csv(args.output_dir / "coverage.csv", coverage)
    scaler, bias, models, settings = experiment.fit(original, args)
    original_fit = scaler, bias, models
    original_metrics = evaluate(original, original_fit)
    experiment.write_csv(args.output_dir / "original_metrics.csv", original_metrics)

    by_scenario = {"original_model": evaluate(tails[0], original_fit)}
    model_settings = {"original_model": settings}
    for seconds, data in tails.items():
        scenario = f"refit_{seconds}s"
        scaler, bias, models, settings = experiment.fit(data, args)
        by_scenario[scenario] = evaluate(data, (scaler, bias, models))
        model_settings[scenario] = settings
    rows = [
        {"scenario": scenario, **row}
        for scenario, metrics in by_scenario.items() for row in metrics
    ]
    experiment.write_csv(args.output_dir / "metrics.csv", rows)
    summary = dict(
        settings={key: value for key, value in vars(args).items() if key != "output_dir"},
        startup_seconds=(0, *STARTUP_SECONDS),
        tail_start_seconds=TAIL_START,
        min_calibration_rows=MIN_CALIBRATION_ROWS,
        fit=model_settings,
        original_pooled_test_metrics=[row for row in original_metrics if row["run"] == "pooled"],
        common_tail_pooled_test_metrics=[row for row in rows if row["run"] == "pooled"],
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
