"""Replay archived magnetic candidates with the fixed-lag FGO."""

import argparse
import csv
from itertools import islice
import json
from pathlib import Path

import numpy as np
from evo.core import metrics as evo
from evo.core.trajectory import PoseTrajectory3D

from repeatability.common import DATA, TEST, names

from .engine import solve


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
CANDIDATE_FIELDS = ("timestamp",) + tuple(
    field for rank in (1, 2, 3) for field in (f"x{rank}", f"y{rank}", f"p10_{rank}")
)


def read_columns(path, fields, limit):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        header = next(reader)
        columns = [header.index(field) for field in fields]
        return np.array(
            [[float(row[index]) for index in columns] for row in islice(reader, limit)],
            dtype=float,
        ).reshape(-1, len(fields))


def pose(t, values):
    half_yaw = values[:, 2] / 2
    xyz = np.column_stack((values[:, :2], np.zeros(len(t))))
    quat = np.column_stack((np.cos(half_yaw), np.zeros((len(t), 2)), np.sin(half_yaw)))
    return PoseTrajectory3D(xyz, quat, t)


def score(method, t, gt, state, mask):
    selected = np.flatnonzero(mask)
    row = dict(method=method, n=len(selected), median_m=None, mean_abs_m=None, p95_m=None,
               within10_pct=None, ape_rmse_m=None, rpe1_rmse_m=None, rpe10_rmse_m=None)
    if not len(selected):
        return row
    error = np.linalg.norm(gt[mask, :2] - state[mask, :2], axis=1)
    row.update(median_m=np.median(error), mean_abs_m=error.mean(),
               p95_m=np.percentile(error, 95), within10_pct=100 * np.mean(error <= 10))
    if method == "single":
        # Unaligned translational APE uses only position.
        row["ape_rmse_m"] = np.sqrt(np.mean(error**2))
        return row

    reference = pose(t[mask], gt[mask])
    estimate = pose(t[mask], state[mask])
    ape = evo.APE(evo.PoseRelation.translation_part)
    ape.process_data((reference, estimate))
    row["ape_rmse_m"] = np.sqrt(np.mean(ape.error**2))
    segments = np.split(selected, np.flatnonzero(np.diff(selected) != 1) + 1)
    for delta in (1, 10):
        errors = []
        for indices in segments:
            if len(indices) <= delta:
                continue
            rpe = evo.RPE(evo.PoseRelation.translation_part, delta=delta,
                          delta_unit=evo.Unit.frames, all_pairs=True)
            rpe.process_data((pose(t[indices], gt[indices]), pose(t[indices], state[indices])))
            errors.append(rpe.error)
        if errors:
            row[f"rpe{delta}_rmse_m"] = np.sqrt(np.mean(np.concatenate(errors)**2))
    return row


def output_dir(run, args):
    suffix = f"_n{args.limit}" if args.limit is not None else ""
    if args.field != "off":
        suffix += f"_field-{args.field}"
    if args.field == "vector":
        suffix += "_bias-" + "_".join(repr(value) for value in args.mag_bias)
    if args.association != "fixed":
        suffix += f"_assoc-{args.association}"
    if args.gru_seed is not None:
        suffix += f"_gru{args.gru_seed}"
    if args.experiment:
        suffix += f"_{args.experiment}"
    return OUTPUT / "fgo" / f"{args.seed}_{args.start}_lag{args.lag}_{run}{suffix}"


def replay(run, args, field_map, gru=None):
    source = OUTPUT / "navigation" / str(args.seed)
    candidates = read_columns(source / "candidates" / f"{run}_new.csv",
                              CANDIDATE_FIELDS, args.limit)
    n = len(candidates)
    if not n:
        raise ValueError(f"{run}: no magnetic candidate rows")
    track = "track30" if args.start == "warm" else "cold30"
    single = read_columns(source / "single" / f"{run}_{track}.csv",
                          ("timestamp", "x", "y"), n)
    basename = names[run] + ".csv"
    raw_limit = 10 * (19 + n) if args.limit is not None else None
    mag_columns = (0,) if args.field == "off" else (0, 4, 5, 6)
    magnetic = np.loadtxt(DATA / "mag_datas" / basename, delimiter=",", skiprows=1,
                          usecols=mag_columns, max_rows=raw_limit, ndmin=2)
    times = magnetic[:, 0]
    mag = None if args.field == "off" else magnetic[9::10, 1:]
    poses = np.loadtxt(DATA / "poses" / basename, delimiter=",", skiprows=1,
                       usecols=(0, 2, 3, 11), max_rows=raw_limit, ndmin=2)
    np.testing.assert_array_equal(times, poses[:, 0])
    sample_times = times[199::10]
    np.testing.assert_allclose(sample_times, candidates[:, 0], rtol=0, atol=1e-5)
    np.testing.assert_allclose(sample_times, single[:, 0], rtol=0, atol=1e-5)
    imu = np.load(OUTPUT / "imu" / f"{run}.npy", allow_pickle=False)
    measurements = candidates[:, 1:].reshape(n, 3, 3)
    start = (poses[9, 1:3], poses[9, 3]) if args.start == "warm" else None
    result = solve(
        times, imu, measurements[:, :, :2], measurements[:, :, 2], start, args.lag,
        field_map=field_map, mag=mag, field_mode=args.field,
        mag_bias=np.asarray(args.mag_bias), association=args.association, gru=gru,
        experiment=args.experiment,
    )
    gt = poses[199::10, 1:]
    live, delayed = result["live"], result["delayed"]
    available = result["available"]
    live_valid = np.isfinite(live).all(axis=1)
    delayed_valid = np.isfinite(delayed).all(axis=1) & np.isfinite(available)
    single_valid = np.isfinite(single[:, 1:]).all(axis=1)
    if args.start == "cold" and not live_valid.any():
        raise ValueError(f"{run}: cold start did not acquire a position within {n} updates")
    mask = live_valid & delayed_valid & single_valid
    if not mask.any():
        raise ValueError(f"{run}: no common epochs for evaluation")
    summary = [
        {**score(method, sample_times, gt, states, mask),
         "total_rows": n, "available_rows": int(valid.sum()), "scored_fraction": mask.mean()}
        for method, states, valid in (("live", live, live_valid), ("delayed", delayed, delayed_valid),
                                      ("single", single[:, 1:], single_valid))
    ]

    folder = output_dir(run, args)
    folder.mkdir(parents=True, exist_ok=False)
    diagnostics = ("field_status", "field_gradient", "field_sigma", "field_residual",
                   "alternatives", "delayed_choice","field_alpha","field_effective_sigma","field_nis")
    with (folder / "config.json").open("x", encoding="utf-8") as file:
        json.dump({**vars(args), "run": run}, file, indent=2, allow_nan=False)
        file.write("\n")
    with (folder / "trajectory.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("timestamp", "live_x", "live_y", "live_yaw", "delayed_x", "delayed_y",
                         "delayed_yaw", "available", "choice", "nis", "sigma", "single_x",
                         "single_y", "scored", *diagnostics))
        for index in range(n):
            writer.writerow((sample_times[index], *live[index], *delayed[index], available[index],
                             result["choice"][index], result["nis"][index], result["sigma"][index],
                             *single[index, 1:], int(mask[index]),
                             *(result[key][index] for key in diagnostics)))
    with (folder / "summary.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    print(f"{run}: {folder}", flush=True)
    a = result["field_alpha"]
    if (gru is not None or args.experiment) and np.isfinite(a).any():
        print("Field alpha p10/50/90",np.nanpercentile(a,[10,50,90]))
    if args.field != "off":
        statuses, counts = np.unique(result["field_status"], return_counts=True)
        print("Field status " + ", ".join(f"{status}={count}" for status, count in
                                          zip(statuses, counts)), flush=True)
    for row in summary:
        if not row["n"]:
            print(f"{row['method']:8} 0/{n}  no common scored rows", flush=True)
            continue
        print(f"{row['method']:8} {row['n']}/{n}  median={row['median_m']:.3f} m  "
              f"mean={row['mean_abs_m']:.3f} m  APE={row['ape_rmse_m']:.3f} m", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run", choices=[*TEST, "all"], required=True)
    parser.add_argument("--lag", type=int, default=20)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", choices=("warm", "cold"), default="warm")
    parser.add_argument("--field", choices=("off", "delta", "vector"), default="off")
    parser.add_argument("--mag-bias", type=float, nargs=3, metavar=("BX", "BY", "BZ"))
    parser.add_argument("--association", choices=("fixed", "mixture"), default="fixed")
    parser.add_argument("--gru-seed",type=int)
    parser.add_argument("--experiment",choices=list("GHIJ"))
    args = parser.parse_args(argv)
    if args.experiment and (args.field!='delta' or args.association!='fixed' or args.gru_seed is not None):
        parser.error('G/H/I/J require --field delta, fixed association and no GRU')
    gru = None
    if args.gru_seed is not None:
        if args.field != "delta" or args.gru_seed<0:
            parser.error("--gru-seed requires --field delta and a nonnegative seed")
        from .gru import predictor
        gru = predictor(args.gru_seed)
    if args.seed < 0 or args.lag < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--seed must be nonnegative and --lag and --limit must be positive")
    if args.mag_bias is not None and args.field != "vector":
        parser.error("--mag-bias requires --field vector")
    if args.mag_bias is not None and not np.isfinite(args.mag_bias).all():
        parser.error("--mag-bias values must be finite")
    args.mag_bias = tuple(float(value or 0) for value in (args.mag_bias or (0, 0, 0)))
    runs = TEST if args.run == "all" else [args.run]
    for run in runs:
        folder = output_dir(run, args)
        if folder.exists():
            parser.error(f"output directory already exists: {folder}")
    field_map = None
    if args.field != "off":
        from .field import FieldMap

        field_map = FieldMap.from_train()
    for run in runs:
        replay(run, args, field_map, gru)


if __name__ == "__main__":
    main()
