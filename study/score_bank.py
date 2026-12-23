"""Score selected multi-ESKF trajectories with the study's evo metrics."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
BANK_RESULTS = HERE.parent / "multi_eskf" / "results"
RUN_IDS = ("F9", "FN", "RN", "C10", "CN", "RX", "L3")
MODES = ("warm", "cold", "warm_exclusive", "cold_exclusive")


def main():
    (HERE / "results").mkdir(exist_ok=True)
    from score import DATA, TEST, errors, metrics, pose, write

    grouped = {mode: [] for mode in MODES}
    rows = []
    for run, recording in zip(RUN_IDS, TEST, strict=True):
        raw = np.loadtxt(DATA / "poses" / f"{recording}.csv", skiprows=1, delimiter=",")
        raw = raw[199::10]
        t = raw[:, 0]
        gt = raw[:, [2, 3, -1]]
        reference = pose(t, gt, f"bank_{run}_ref")
        for mode in MODES:
            with np.load(BANK_RESULTS / f"{run}_{mode}.npz") as archive:
                np.testing.assert_allclose(t, archive["timestamp"], rtol=0, atol=1e-5)
                state = archive["state"][np.arange(len(t)), archive["selected"]]
            yaw = Rotation.from_quat(state[:, 6:10]).as_euler("xyz")[:, 2]
            trajectory = np.column_stack((state[:, :2], yaw))
            values = errors(t, gt, trajectory, f"bank_{run}_{mode}", reference)
            grouped[mode].append(values)
            rows.append(dict(mode=mode, run=run, **metrics(values)))

    for mode, runs in grouped.items():
        pooled = [np.concatenate(values) for values in zip(*runs)]
        rows.append(dict(mode=mode, run="all", **metrics(pooled)))
    write("bank_evo", rows)


if __name__ == "__main__":
    main()
