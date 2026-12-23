"""Test whether causal IMU windows predict matched Mag4D vector residuals."""

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repeatability.common import TEST, TRAIN, load

VALIDATION = "F8"
WINDOWS = (0.25, 0.5, 1.0, 2.0)
MAX_IMU_GAP = 0.05
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)


def imu_features(query_times, imu):
    """Return one row per query time, with NaN for incomplete IMU coverage."""
    if imu.ndim != 2 or imu.shape[1] != 7 or len(imu) < 2:
        raise ValueError("Expected at least two rows of t, gx, gy, gz, ax, ay, az")
    if not np.isfinite(imu).all() or np.any(np.diff(imu[:, 0]) < 0):
        raise ValueError("IMU data must be finite and sorted by timestamp")
    times, axes = imu[:, 0], imu[:, 1:]
    channels = np.column_stack(
        (axes, np.linalg.norm(axes[:, :3], axis=1), np.linalg.norm(axes[:, 3:], axis=1))
    )
    sums = np.vstack((np.zeros(channels.shape[1]), np.cumsum(channels, axis=0)))
    squares = np.vstack((np.zeros(channels.shape[1]), np.cumsum(channels**2, axis=0)))
    gap_counts = np.r_[0, np.cumsum(np.diff(times) > MAX_IMU_GAP)]
    end = np.searchsorted(times, query_times, side="right")
    last = np.maximum(end - 1, 0)
    stats = []
    for window in WINDOWS:
        lower = query_times - window
        start = np.searchsorted(times, lower, side="left")
        first = np.minimum(start, len(times) - 1)
        count = end - start
        valid = (
            (count >= 2)
            & (lower >= times[0])
            & (times[first] - lower <= MAX_IMU_GAP)
            & (query_times - times[last] <= MAX_IMU_GAP)
            & (gap_counts[first] == gap_counts[last])
        )
        mean = np.full((len(query_times), channels.shape[1]), np.nan)
        deviation = mean.copy()
        left, right, samples = start[valid], end[valid], count[valid, None]
        mean[valid] = (sums[right] - sums[left]) / samples
        variance = (squares[right] - squares[left]) / samples - mean[valid] ** 2
        deviation[valid] = np.sqrt(np.maximum(variance, 0))
        stats.extend((mean, deviation))
    return np.column_stack(stats)


def reference_field(query, sources, radius, max_angle, min_sources):
    """Average one closest admissible world-frame vector from each source."""
    counts = np.zeros(len(query.t), dtype=int)
    summed_world = np.zeros_like(query.v, dtype=float)
    min_trace = 1 + 2 * np.cos(np.deg2rad(max_angle))
    for source in sources:
        for start in range(0, len(query.t), 128):
            stop = min(start + 128, len(query.t))
            neighbors = source.tree.query_ball_point(query.xy[start:stop], radius)
            for index, candidates in enumerate(neighbors, start):
                if not candidates:
                    continue
                trace = np.einsum("ijk,jk->i", source.record.rot[candidates], query.rot[index])
                eligible = np.asarray(candidates)[trace >= min_trace - 1e-12]
                if not len(eligible):
                    continue
                offsets = source.record.xy[eligible] - query.xy[index]
                distance_sq = np.einsum("ij,ij->i", offsets, offsets)
                nearest = eligible[np.lexsort((eligible, distance_sq))[0]]
                summed_world[index] += source.world[nearest]
                counts[index] += 1
    valid = counts >= min_sources
    field = np.full_like(summed_world, np.nan)
    field[valid] = np.einsum(
        "ijk,ij->ik", query.rot[valid], summed_world[valid] / counts[valid, None]
    )
    return field, counts


def prepare(args):
    records = {key: load(key) for key in [*TRAIN, VALIDATION, *TEST]}
    sources = {
        key: SimpleNamespace(
            record=records[key],
            tree=cKDTree(records[key].xy),
            world=np.einsum("ijk,ik->ij", records[key].rot, records[key].v),
        )
        for key in TRAIN
    }
    data = {}
    coverage = []
    for key, record in records.items():
        field, count = reference_field(
            record, [source for name, source in sources.items() if key != name],
            args.radius, args.max_angle, args.min_sources,
        )
        imu = np.load(ROOT / "fusion" / "imu" / f"{key}.npy", allow_pickle=False)
        features = imu_features(record.t, imu)
        targets = record.v - field
        imu_valid = np.isfinite(features).all(axis=1)
        reference_valid = count >= args.min_sources
        valid = imu_valid & reference_valid
        split = "train" if key in TRAIN else "validation" if key == VALIDATION else "test"
        data[key] = SimpleNamespace(x=features, y=targets, valid=valid, imu_valid=imu_valid)
        coverage.append(dict(
            run=key, split=split, rows=len(record.t), imu_rows=int(imu_valid.sum()),
            reference_rows=int(reference_valid.sum()), matched_rows=int(valid.sum()),
            matched_fraction=float(valid.mean()),
            mean_sources_matched=float(count[valid].mean()) if valid.any() else None,
        ))
    return data, coverage


def fit(data, args):
    x_train = np.concatenate([data[key].x[data[key].valid] for key in TRAIN])
    y_train = np.concatenate([data[key].y[data[key].valid] for key in TRAIN])
    validation = data[VALIDATION]
    if not len(y_train) or not validation.valid.any():
        raise ValueError("Need matched samples in TRAIN and F8 to fit and select models")
    scaler = StandardScaler().fit(x_train)
    x_train = scaler.transform(x_train)
    x_val = scaler.transform(validation.x[validation.valid])
    y_val = validation.y[validation.valid]
    bias = y_train.mean(axis=0)

    def validation_loss(model):
        return float(np.mean((model.predict(x_val) - y_val) ** 2))

    ridge_models = [
        (alpha, Ridge(alpha=alpha).fit(x_train, y_train)) for alpha in RIDGE_ALPHAS
    ]
    alpha, ridge = min(ridge_models, key=lambda fit: validation_loss(fit[1]))
    mlp = MLPRegressor(hidden_layer_sizes=(64,), batch_size=256, random_state=args.seed)
    best_loss = np.inf
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        mlp.partial_fit(x_train, y_train)
        loss = validation_loss(mlp)
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            coefficients = [value.copy() for value in mlp.coefs_]
            intercepts = [value.copy() for value in mlp.intercepts_]
    if not best_epoch:
        raise ValueError("MLP validation loss did not become finite")
    mlp.coefs_, mlp.intercepts_ = coefficients, intercepts
    return scaler, bias, {"ridge": ridge, "mlp": mlp}, dict(
        ridge_alpha=alpha, mlp_epoch=best_epoch, mlp_validation_component_mse=best_loss,
        ridge_validation_component_mse=validation_loss(ridge), train_bias=bias.tolist(),
    )


def predict(data, scaler, bias, models):
    predictions = {}
    for key, run in data.items():
        predictions[key] = {
            "zero": np.zeros_like(run.y),
            "train_bias": np.broadcast_to(bias, run.y.shape),
        }
        if run.imu_valid.any():
            x = scaler.transform(run.x[run.imu_valid])
        for name, model in models.items():
            field = np.full_like(run.y, np.nan)
            if run.imu_valid.any():
                field[run.imu_valid] = model.predict(x)
            predictions[key][name] = field
    return predictions


def centered_sums(key, data, predictions, model, shift):
    run = data[key]
    target = run.y
    predicted = np.roll(predictions[key][model], shift, axis=0)
    valid = np.isfinite(target).all(axis=1) & np.roll(run.imu_valid, shift)
    if not valid.any():
        return 0.0, 0.0
    target, predicted = target[valid], predicted[valid]
    centered_target = target - target.mean(axis=0)
    centered_prediction = predicted - predicted.mean(axis=0)
    return np.sum((centered_target - centered_prediction) ** 2), np.sum(centered_target**2)


def skill(error, reference_error):
    return float(1 - error / reference_error) if reference_error > 0 else None


def metrics(data, predictions):
    rows = []
    groups = [(key, [key]) for key in data] + [("pooled", TEST)]
    for label, keys in groups:
        target = np.concatenate([data[key].y[data[key].valid] for key in keys])
        split = "train" if label in TRAIN else "validation" if label == VALIDATION else "test"
        for model in predictions[keys[0]]:
            prediction = np.concatenate(
                [predictions[key][model][data[key].valid] for key in keys]
            )
            fixed_bias = np.concatenate(
                [predictions[key]["train_bias"][data[key].valid] for key in keys]
            )
            error = target - prediction
            sse = np.sum(error**2)
            centered_sse, centered_sst = np.sum([
                centered_sums(key, data, predictions, model, 0) for key in keys
            ], axis=0)
            rows.append(dict(
                run=label, split=split, model=model, rows=len(target),
                vector_rmse=float(np.sqrt(sse / len(target))) if len(target) else None,
                component_mae=float(np.mean(np.abs(error))) if len(target) else None,
                skill_vs_zero=skill(sse, np.sum(target**2)),
                skill_vs_train_bias=skill(sse, np.sum((target - fixed_bias)**2)),
                centered_r2=skill(centered_sse, centered_sst) if len(target) else None,
            ))
    return rows


def shift_test(data, predictions, permutations, seed):
    # Keep every Mag4D timestamp on its original grid, including unmatched rows.
    # Within each shift, compare only finite pairs and center each run separately.
    keys = [key for key in TEST if data[key].valid.any()]
    generator = np.random.default_rng(seed)
    shifts = np.column_stack([
        generator.integers(len(data[key].y), size=permutations) for key in keys
    ]) if keys else np.empty((permutations, 0), dtype=int)
    rows = []
    results = {}
    for model in ("ridge", "mlp"):
        def score(offsets):
            sse, sst = 0.0, 0.0
            for key, offset in zip(keys, offsets):
                run_sse, run_sst = centered_sums(key, data, predictions, model, offset)
                sse += run_sse
                sst += run_sst
            return skill(sse, sst)

        observed = score(np.zeros(len(keys), dtype=int))
        rows.append(dict(model=model, permutation=0, centered_r2=observed))
        null = []
        for index, offsets in enumerate(shifts, start=1):
            value = score(offsets)
            rows.append(dict(model=model, permutation=index, centered_r2=value))
            null.append(value)
        missing = null.count(None)
        p = None if observed is None or missing else (
            1 + sum(value >= observed for value in null)
        ) / (permutations + 1)
        results[model] = dict(
            observed_centered_r2=observed, p_value=p, undefined_permutations=missing,
        )
    return rows, results


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--radius", type=float, default=2.0)
    parser.add_argument("--max-angle", type=float, default=25.0)
    parser.add_argument("--min-sources", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--permutations", type=int, default=199)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not np.isfinite(args.radius) or args.radius <= 0 or not 0 <= args.max_angle <= 180:
        parser.error("--radius must be finite and positive, and --max-angle in [0, 180]")
    if not 1 <= args.min_sources <= len(TRAIN) - 1:
        parser.error(f"--min-sources must be in [1, {len(TRAIN) - 1}]")
    if min(args.epochs, args.permutations) < 1 or not 0 <= args.seed < 2**32:
        parser.error("--epochs and --permutations must be positive, and --seed in [0, 2**32)")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data, coverage = prepare(args)
    write_csv(args.output_dir / "coverage.csv", coverage)
    scaler, bias, models, model_settings = fit(data, args)
    predictions = predict(data, scaler, bias, models)
    metric_rows = metrics(data, predictions)
    shifts, tests = shift_test(data, predictions, args.permutations, args.seed)
    write_csv(args.output_dir / "metrics.csv", metric_rows)
    write_csv(args.output_dir / "shift_test.csv", shifts)
    summary = dict(
        settings={key: value for key, value in vars(args).items() if key != "output_dir"},
        windows_seconds=WINDOWS, max_imu_gap_seconds=MAX_IMU_GAP,
        splits=dict(train=TRAIN, validation=[VALIDATION], test=TEST),
        fit=model_settings,
        pooled_test_metrics={row["model"]: row for row in metric_rows if row["run"] == "pooled"},
        shift_test=tests,
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
