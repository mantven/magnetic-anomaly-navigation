"""Closed-loop association experiments on a shared STGRL map."""
import numpy as np
from scipy.spatial import cKDTree
from .engine import solve


class Selector:
    def __init__(self, mode, tree, bank, query):
        self.mode = mode
        self.tree = tree
        self.bank = bank
        self.query = query
        # A negative count marks an epoch skipped by the correction interval.
        self.count = np.full(len(query), -1, dtype=int)
        self.radius = np.full(len(query), np.nan)
        self.selected = np.full((len(query), 2), np.nan)

    def __call__(self, t, forecast, covariance, innovation_cov):
        if self.mode == "M5":
            # Soft spatial penalty only for association. The graph gets raw XY.
            delta = self.tree.data - forecast
            whitened = np.linalg.solve(np.linalg.cholesky(innovation_cov), delta.T)
            scores = self.bank @ self.query[t] / .07 - .5 * (whitened**2).sum(axis=0)
            self.count[t] = len(delta)
            index = np.argmax(scores)
        else:
            if self.mode == "M4":
                largest = max(0., np.linalg.eigvalsh(covariance)[-1])
                radius = np.clip(3*np.sqrt(largest), 5., 50.)
            else:
                radius = {"M1":5., "M2":10., "M3":20., "M6":5.}[self.mode]
            self.radius[t] = radius
            ids = self.tree.query_ball_point(forecast, radius, return_sorted=True)
            self.count[t] = len(ids)
            if not ids:
                return None
            if self.mode == "M6":
                index = ids[np.argmin(np.linalg.norm(self.tree.data[ids]-forecast, axis=1))]
            else:
                index = ids[np.argmax(self.bank[ids] @ self.query[t])]
        self.selected[t] = self.tree.data[index]
        return self.selected[t]


def compare(data, times, imu, start, settings, seed, name, soft=False):
    tree = cKDTree(data["xy"])
    bank, query, anchors = data["bank"], data["query"], data["anchors"]
    outputs = {"timestamp":data["timestamp"]}
    if soft:
        for method, prefix in (("NCC_M5", "ncc_"), ("STGRL_M5", "")):
            selector = Selector("M5", tree, data[prefix+"bank"], data[prefix+"query"])
            path, nis, accepted = solve(times, imu, anchors, start, select=selector, **settings)
            outputs[method] = path
            outputs[method+"_accepted"] = accepted
            outputs[method+"_nis"] = nis
            outputs[method+"_xy"] = selector.selected
            print(seed, name, method, int(accepted.sum()), "fixes", flush=True)
        return outputs
    for mode in ("M0","M1","M2","M3","M4","M5","M6"):
        select = None if mode == "M0" else Selector(mode, tree, bank, query)
        path, nis, accepted = solve(times, imu, anchors, start, select=select, **settings)
        outputs[mode] = path
        outputs[mode+"_accepted"] = accepted
        outputs[mode+"_nis"] = nis
        if select is not None:
            outputs[mode+"_count"] = select.count
            outputs[mode+"_radius"] = select.radius
            outputs[mode+"_xy"] = select.selected
        print(seed, name, mode, int(accepted.sum()), "fixes", flush=True)
    return outputs
