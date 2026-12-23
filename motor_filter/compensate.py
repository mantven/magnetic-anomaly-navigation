"""Causal three-axis subtraction of motor interference from a magnetometer."""

import argparse
import csv
import hashlib
import json
import math
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


MAGNETIC = ("Mx", "My", "Mz")
REFERENCE = ("Mx_ref", "My_ref", "Mz_ref")
SYNTHETIC_MOTORS = ("motor_current_a", "motor_speed_rps")
SYNTHETIC_MARKER = "synthetic_motor"
CHECKPOINT_VERSION = 1


@dataclass
class Table:
    path: Path
    fields: list[str]
    rows: list[dict[str, str]]

    def numeric(self, fields):
        missing = [field for field in fields if field not in self.fields]
        if missing:
            raise ValueError(f"{self.path}: missing columns {', '.join(missing)}")
        values = np.empty((len(self.rows), len(fields)), dtype=np.float64)
        for index, row in enumerate(self.rows):
            for column, field in enumerate(fields):
                try:
                    value = float(row[field])
                except (TypeError, ValueError):
                    raise ValueError(
                        f"{self.path}: row {index + 2}, {field} must be a number"
                    ) from None
                if not math.isfinite(value):
                    raise ValueError(f"{self.path}: row {index + 2}, {field} is not finite")
                values[index, column] = value
        return values


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or any(not f for f in fields):
            raise ValueError(f"{path}: CSV headers must be nonempty and unique")
        rows = list(reader)
    if not fields or not rows:
        raise ValueError(f"{path}: expected a header and data rows")
    for index, row in enumerate(rows):
        if None in row or None in row.values():
            raise ValueError(f"{path}: row {index + 2} has an unexpected number of columns")
    return Table(path, fields, rows)


def check_motor_columns(columns):
    reserved = {"timestamp", "x", "y", "z", "|m|", "mx", "my", "mz", SYNTHETIC_MARKER}
    keys = [name.casefold() for name in columns]
    if len(set(keys)) != len(keys) or any(
        not name or name in reserved or name.endswith("_ref") for name in keys
    ):
        raise ValueError("Motor columns must be distinct telemetry fields")


def check_splits(paths):
    seen = set()
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        signature = digest.digest()
        if signature in seen:
            raise ValueError(f"{path}: a recording or identical copy was provided twice")
        seen.add(signature)


def intervals(time, source):
    dt = np.diff(time)
    if len(dt) == 0:
        raise ValueError(f"{source}: at least two samples required")
    if np.any(~np.isfinite(dt) | (dt <= 0)):
        raise ValueError(f"{source}: timestamps must increase in seconds")
    return dt


def check_timing(time, source, dt, tolerance):
    intervals_s = intervals(time, source)
    bad = np.flatnonzero(abs(intervals_s - dt) > tolerance * dt)
    if bad.size:
        j = int(bad[0])
        raise ValueError(
            f"{source}: interval between rows {j + 2} and {j + 3} is "
            f"{intervals_s[j]:.6g} s, expected {dt:.6g} s ± {tolerance:.1%}. "
            "Synchronize and resample to the training rate or split at the gap."
        )


def reference_field(table, motors, magnetic, off_rows):
    if all(field in table.fields for field in REFERENCE):
        if off_rows:
            raise ValueError(f"{table.path}: choose reference columns or --off-rows, not both")
        return table.numeric(REFERENCE)
    if any(field in table.fields for field in REFERENCE):
        raise ValueError(f"{table.path}: all three reference columns are required")
    if off_rows < 3 or off_rows >= len(magnetic):
        raise ValueError(
            f"{table.path}: supply the three reference columns or specify at least "
            "three initial motor-off rows in stationary calibration data"
        )
    if np.any(motors[:off_rows] != 0):
        raise ValueError(f"{table.path}: every motor channel must be zero in the initial off rows")
    return np.broadcast_to(np.median(magnetic[:off_rows], axis=0), magnetic.shape)


def windows(motors, count):
    view = np.lib.stride_tricks.sliding_window_view(motors, count, axis=0)
    return view.transpose(0, 2, 1)


def features(history, scale):
    return (history / scale).reshape(len(history), -1).astype(np.float32)


def within_motor_bounds(values, bounds):
    low, high = map(np.asarray, bounds)
    margin = 1e-6 * np.maximum(np.maximum(abs(low), abs(high)), 1.0)
    return (values >= low - margin) & (values <= high + margin)


def eligible(history, bounds):
    within = within_motor_bounds(history, bounds).all(axis=(1, 2))
    active = np.any(history[:, -1, :] != 0, axis=1)
    return within & active, within, active


class MotorNet(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_count, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )

    def forward(self, history):
        zero = history.new_zeros((1, history.shape[1]))
        return self.net(history) - self.net(zero)


def fit_neural(x_train, target_train, x_val, target_val, target_scale, epochs, seed):
    torch.manual_seed(seed)
    net = MotorNet(x_train.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(x_train)
    y = torch.from_numpy((target_train / target_scale).astype(np.float32))
    x_val = torch.from_numpy(x_val)
    best_loss = float("inf")
    best = None
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        net.train()
        indices = torch.from_numpy(rng.permutation(len(x)))
        for ids in indices.split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(net(x[ids]), y[ids])
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(part) for part in x_val.split(4096)]).numpy()
        error = pred * target_scale - target_val
        loss = float(np.mean(np.sum(error**2, axis=1)))
        if loss < best_loss:
            best_loss = loss
            best = {key: value.detach().clone() for key, value in net.state_dict().items()}
            best_epoch = epoch
    if best is None:
        raise ValueError("Training diverged. Check magnetic values and telemetry scaling.")
    net.load_state_dict(best)
    return net, best_epoch


def correction(motors, config, net, linear=None):
    effect = np.zeros((len(motors), 3))
    status = np.full(len(motors), "warmup", dtype="<U12")
    count = config["window"]
    if len(motors) < count:
        return effect, status
    history = windows(motors, count)
    apply, within, active = eligible(history, config["bounds"])
    aligned_status = status[count - 1 :]
    aligned_status[~active] = "off"
    aligned_status[active & ~within] = "out_of_range"
    aligned_status[apply] = "applied"
    if apply.any():
        x = features(history[apply], np.asarray(config["motor_scale"]))
        if linear is None:
            with torch.no_grad():
                pred = torch.cat([net(part) for part in torch.from_numpy(x).split(4096)]).numpy()
            pred = pred * np.asarray(config["target_scale"])
        else:
            pred = x @ linear
        if not np.isfinite(pred).all():
            raise ValueError("The model produced a nonfinite correction")
        indices = np.flatnonzero(apply) + count - 1
        effect[indices] = pred
    return effect, status


def metrics(error):
    if not len(error):
        return None
    norms = np.linalg.norm(error, axis=1)
    return {
        "rows": len(error),
        "rmse_vector": float(np.sqrt(np.mean(norms**2))),
        "mae_vector": float(norms.mean()),
        "p95_vector": float(np.percentile(norms, 95)),
        "rmse_axes": np.sqrt(np.mean(error**2, axis=0)).tolist(),
    }


def evaluate(records, config, net, linear):
    combined = []
    files = []
    for table, _, motors, target in records:
        neural, status = correction(motors, config, net)
        baseline, _ = correction(motors, config, net, linear)
        combined.append((target, target - baseline, target - neural, status))
        files.append({"file": str(table.path), **summarize(*combined[-1])})
    return {"pooled": summarize(*(np.concatenate(column) for column in zip(*combined))), "files": files}


def summarize(raw, linear, neural, status):
    mask = status == "applied"
    return {
        "status_counts": {key: int((status == key).sum())
                          for key in ("applied", "warmup", "off", "out_of_range")},
        "all": {key: metrics(error)
                for key, error in zip(("raw", "linear", "neural"), (raw, linear, neural))},
        "applied_only": {key: metrics(error[mask])
                         for key, error in zip(("raw", "linear", "neural"), (raw, linear, neural))},
    }


def unused_outputs(*paths):
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Output paths must be different")
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Choose a new output path: {path}")
        if not path.parent.is_dir():
            raise ValueError(f"Output directory does not exist: {path.parent}")


@contextmanager
def new_file(path, binary=False):
    handle = path.open("xb") if binary else path.open("x", encoding="utf-8", newline="")
    try:
        with handle:
            yield handle
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def write_rows(path, fields, rows):
    with new_file(path) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_calibration(paths, columns, off_rows):
    records = []
    for path in paths:
        table = read_table(path)
        motors = table.numeric(columns)
        magnetic = table.numeric(MAGNETIC)
        reference = reference_field(table, motors, magnetic, off_rows)
        time = table.numeric(("timestamp",))[:, 0]
        records.append((table, time, motors, magnetic - reference))
    return records


def train(args):
    if args.window < 1 or args.epochs < 1 or args.off_rows < 0:
        raise ValueError("Window and epochs must be positive and off rows nonnegative")
    if not 0 < args.rate_tolerance < 0.5:
        raise ValueError("Rate tolerance must be between 0 and 0.5")
    check_motor_columns(args.motor_cols)
    unused_outputs(args.model, args.report)
    check_splits(args.train + args.val + args.test)
    training, validation, test = [
        load_calibration(paths, args.motor_cols, args.off_rows)
        for paths in (args.train, args.val, args.test)
    ]
    synthetic = {SYNTHETIC_MARKER in record[0].fields
                 for record in training + validation + test}
    if len(synthetic) != 1:
        raise ValueError("Use either real calibration or synthetic recordings throughout")
    rate = float(np.median(np.concatenate([intervals(t, tab.path) for tab, t, _, _ in training])))
    for table, time, _, _ in training + validation + test:
        check_timing(time, table.path, rate, args.rate_tolerance)
        if len(time) < args.window:
            raise ValueError(f"{table.path}: recording shorter than the requested window")
    all_motors = np.concatenate([motors for _, _, motors, _ in training])
    scale = np.maximum(np.max(abs(all_motors), axis=0), 1e-9)
    bounds = [all_motors.min(axis=0).tolist(), all_motors.max(axis=0).tolist()]

    def matrix(records):
        x_parts, y_parts = [], []
        for _, _, motors, target in records:
            history = windows(motors, args.window)
            mask, _, _ = eligible(history, bounds)
            if mask.any():
                x_parts.append(features(history[mask], scale))
                y_parts.append(target[args.window - 1 :][mask])
        if not x_parts:
            raise ValueError("A training or validation split has no in-range active motor windows")
        return np.concatenate(x_parts), np.concatenate(y_parts)

    x, y = matrix(training)
    x_val, y_val = matrix(validation)
    target_scale = np.maximum(np.sqrt(np.mean(y**2, axis=0)), 1e-6)
    linear = np.linalg.lstsq(x.astype(np.float64), y, rcond=1e-6)[0]
    net, best_epoch = fit_neural(x, y, x_val, y_val, target_scale, args.epochs, args.seed)
    config = {
        "version": CHECKPOINT_VERSION, "motor_cols": args.motor_cols, "window": args.window,
        "dt": rate, "tolerance": args.rate_tolerance, "bounds": bounds,
        "motor_scale": scale.tolist(), "target_scale": target_scale.tolist(),
        "synthetic": synthetic.pop(), "best_epoch": best_epoch,
    }
    report = {
        **config, "seed": args.seed, "training_files": [str(p) for p in args.train],
        "validation": evaluate(validation, config, net, linear),
        "test": evaluate(test, config, net, linear),
    }
    with new_file(args.model, binary=True) as handle:
        torch.save({"config": config, "state": net.state_dict()}, handle)
        with new_file(args.report) as report_file:
            json.dump(report, report_file, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(report["test"]["pooled"], ensure_ascii=False, indent=2))


def replace_field(row, corrected, has_magnitude):
    updated = {**row, **dict(zip(MAGNETIC, map(str, corrected)))}
    if has_magnitude:
        updated["|M|"] = str(np.linalg.norm(corrected))
    return updated


def apply(args):
    paths = (args.output, args.audit) if args.audit else (args.output,)
    unused_outputs(*paths)
    payload = torch.load(args.model, weights_only=True, map_location="cpu")
    config = payload["config"]
    if config["version"] != CHECKPOINT_VERSION:
        raise ValueError("Unsupported model checkpoint version")
    table = read_table(args.input)
    if config["synthetic"] != (SYNTHETIC_MARKER in table.fields):
        raise ValueError("Synthetic models require synthetic input and real models require real input")
    motors = table.numeric(config["motor_cols"])
    time = table.numeric(("timestamp",))[:, 0]
    check_timing(time, table.path, config["dt"], config["tolerance"])
    magnetic = table.numeric(MAGNETIC)
    net = MotorNet(len(config["motor_cols"]) * config["window"])
    net.load_state_dict(payload["state"])
    net.eval()
    effect, status = correction(motors, config, net)
    corrected = magnetic - effect
    with new_file(args.output) as handle:
        writer = csv.DictWriter(handle, fieldnames=table.fields)
        writer.writeheader()
        for i, row in enumerate(table.rows):
            writer.writerow(
                replace_field(row, corrected[i], "|M|" in table.fields)
                if status[i] == "applied" else row
            )
        if args.audit:
            write_rows(args.audit, ("timestamp", "dMx", "dMy", "dMz", "status"), (
                dict(zip(("timestamp", "dMx", "dMy", "dMz", "status"),
                         (row["timestamp"], *effect[i], status[i])))
                for i, row in enumerate(table.rows)
            ))
    print(json.dumps({tag: int((status == tag).sum()) for tag in np.unique(status)}))


def artificial_interference(n, rng):
    # Independent excitation per recording, with a shared synthetic motor response.
    commands = rng.choice(np.linspace(-1, 1, 33), size=(n + 11) // 12)
    current = 6 * np.repeat(commands, 12)[:n]
    current[:20] = 0
    speed = np.zeros(n)
    effect = np.zeros((n, 3))
    slow = 0.0
    for i, amp in enumerate(current):
        previous = current[i - 1] if i else 0
        slow = 0.78 * slow + 0.22 * amp
        speed[i] = 5 * slow
        a = amp / 6
        s = speed[i] / 30
        transient = (amp - previous) / 6
        effect[i] = (
            3.2 * a + 1.8 * s * s + 0.7 * transient,
            -2.0 * a + 1.5 * a * s + 0.4 * transient,
            2.4 * a**3 - 1.3 * s + 0.6 * transient,
        )
    return np.column_stack((current, speed)), effect


def synthetic(args):
    paths = (args.train, args.val, args.test)
    check_splits(paths)
    unused_outputs(args.output_dir)
    tables = [read_table(path) for path in paths]
    reserved = {*SYNTHETIC_MOTORS, *REFERENCE, SYNTHETIC_MARKER}
    for table in tables:
        if reserved.intersection(table.fields):
            raise ValueError(f"{table.path}: input already contains synthetic telemetry or reference columns")
        table.numeric(MAGNETIC)
        intervals(table.numeric(("timestamp",))[:, 0], table.path)
    args.output_dir.mkdir()
    names = ("train", "val", "test")
    for table, name, seed in zip(tables, names, np.random.SeedSequence(args.seed).spawn(3)):
        clean = table.numeric(MAGNETIC)
        motors, effect = artificial_interference(len(clean), np.random.default_rng(seed))
        fields = [*table.fields, *SYNTHETIC_MOTORS, *REFERENCE, SYNTHETIC_MARKER]
        output = (
            {
                **replace_field(row, clean[i] + effect[i], "|M|" in table.fields),
                **dict(zip(SYNTHETIC_MOTORS, motors[i])),
                **dict(zip(REFERENCE, (row[field] for field in MAGNETIC))),
                SYNTHETIC_MARKER: 1,
            }
            for i, row in enumerate(table.rows)
        )
        write_rows(args.output_dir / (name + ".csv"), fields, output)
    print(f"Synthetic motor interference added in {args.output_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    for split in ("train", "val", "test"):
        fit.add_argument(f"--{split}", nargs="+", required=True, type=Path)
    fit.add_argument("--motor-cols", nargs="+", required=True)
    fit.add_argument("--model", required=True, type=Path)
    fit.add_argument("--report", required=True, type=Path)
    fit.add_argument("--window", type=int, default=16)
    fit.add_argument("--off-rows", type=int, default=0)
    fit.add_argument("--epochs", type=int, default=50)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--rate-tolerance", type=float, default=0.20)
    fit.set_defaults(action=train)
    use = commands.add_parser("apply")
    for option in ("model", "input", "output"):
        use.add_argument(f"--{option}", required=True, type=Path)
    use.add_argument("--audit", type=Path)
    use.set_defaults(action=apply)
    demo = commands.add_parser("synthetic")
    for option in ("train", "val", "test", "output-dir"):
        demo.add_argument(f"--{option}", required=True, type=Path)
    demo.add_argument("--seed", type=int, default=42)
    demo.set_defaults(action=synthetic)
    args = parser.parse_args(argv)
    try:
        torch.set_num_threads(min(4, torch.get_num_threads()))
        args.action(args)
    except (OSError, ValueError, RuntimeError, csv.Error) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
