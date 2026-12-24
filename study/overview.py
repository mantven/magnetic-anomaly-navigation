"""Rebuild the two aggregate figures after study.score --with-graph."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from repeatability.common import TEST, names

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ("study/results" if ROOT == Path("/work") else "output/main/results")
OUT = DATA / "plots"
COLORS = {"NCC": "#ad4915", "STGRL": "#1661ae",
          "NCC_FGO": "#893a9e", "STGRL_FGO": "#00765f",
          "NCC_PF_FGO": "#996700", "STGRL_PF_FGO": "#335562"}


def main():
    OUT.mkdir(exist_ok=True)
    with (DATA / "per_seed.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True})
    bars, panels = plt.subplots(1, 3, figsize=(17, 4.6), layout="constrained")
    curves, ax = plt.subplots(figsize=(10, 5.4), layout="constrained")
    fields = ["median_m", "mean_abs_m", "ape_rmse_m"]
    for i, (method, color) in enumerate(COLORS.items()):
        group = [row for row in rows if row["method"] == method]
        assert sorted(int(row["seed"]) for row in group) == [17, 42, 71]
        values = np.array([[float(r[key]) for key in fields] for r in group])
        panel = panels[i // 2]
        label = method.replace("_", " + ")
        heights = values.mean(axis=0)
        spread = values.std(axis=0, ddof=1)
        x = np.arange(3) + (i % 2 - .5) * .38
        panel.bar(x, heights, .34, yerr=spread, capsize=4, color=color, label=label)
        for pos, h, sd in zip(x, heights, spread):
            panel.annotate(f"{h:.2f}".replace(".", ","), (pos, h + sd),
                           xytext=(0, 5), textcoords="offset points", ha="center")
        errors = []
        for row in group:
            parts = []
            for run in TEST:
                base = DATA / "tum" / names[run]
                ref = np.loadtxt(f"{base}_ref.tum", usecols=(0, 1, 2))
                est = np.loadtxt(f"{base}_{method}_{row['seed']}.tum", usecols=(0, 1, 2))
                np.testing.assert_array_equal(ref[:, 0], est[:, 0])
                parts.append(np.linalg.norm(est[:, 1:] - ref[:, 1:], axis=1))
            e = np.concatenate(parts)
            assert len(e) == int(row["n"])
            np.testing.assert_allclose(e.mean(), float(row["mean_abs_m"]))
            errors.append(e)
        e = np.sort(np.concatenate(errors))
        ax.step(e, 100 * np.arange(1, len(e)+1) / len(e), where="post",
                color=color, lw=2.2, label=f"{label}   {100*np.mean(e <= 10):.1f}% ≤ 10 м")
    for panel, title in zip(panels, ["Поиск по карте", "IMU и граф", "Фильтр частиц, IMU и граф"]):
        panel.set_title(title, pad=12)
        panel.set_xticks(range(3), ["Медиана", "Средняя", "APE RMSE"])
        panel.set_ylabel("Ошибка, м")
        panel.set_ylim(0, panel.get_ylim()[1]*1.32)
        panel.grid(axis="y", alpha=.2)
        panel.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)
    bars.suptitle("Семь проходов Mag4D  ·  среднее и стандартное отклонение по трём запускам")
    bars.savefig(OUT / "methods_comparison.png", dpi=180)
    ax.set_xscale("symlog", linthresh=1)
    ax.set(xlim=(0, 1000), ylim=(0, 102), xlabel="Порог ошибки, м",
           ylabel="Доля оценок в пределах порога, %", title="Абсолютная ошибка положения  ·  семь проходов, три запуска")
    ax.set_xticks([0, 1, 3, 10, 30, 100, 300, 1000], ["0","1","3","10","30","100","300","1000"])
    ax.axvline(10, ls="--", color="#64748b")
    ax.grid(alpha=.22)
    ax.legend(loc="lower right")
    curves.savefig(OUT / "error_distribution.png", dpi=180)
    # Generate LaTeX rows from the same three runs as the plots.
    lines = []
    for method in COLORS:
        group = [r for r in rows if r["method"] == method]
        columns = [method.replace("_PF", " + PF").replace("_FGO", " + граф")]
        for key in ("mean_abs_m", "median_m", "ape_rmse_m", "rpe1_rmse_m", "rpe10_rmse_m"):
            values = np.array([float(r[key]) for r in group])
            columns.append(f"{values.mean():.2f}±{values.std(ddof=1):.2f}".replace(".", ","))
        lines.append(" & ".join(columns) + r"\\")
    (OUT / "methods_pf_fgo.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
