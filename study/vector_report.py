"""Build the report figures and table from vector score exports."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from repeatability.common import TEST, names

root = Path(__file__).resolve().parents[1]
src = root / ("study/results" if root == Path("/work") else "output/main/results") / "vector"
out = src / "plots"
out.mkdir(exist_ok=True)
def read(name):
    with (src / (name + ".csv")).open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))

summary = read("summary")
routes = {(r["method"], r["run"]): float(r["median_m"]) for r in read("route_summary")}
runs = read("by_run")
assert len(runs) == 105 and len(summary) == 5
colors = ["#ae4916", "#863e9b", "#0958ac", "#008268", "#c83255"]
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
labels, grid, tex = [], [], []
for row, color in zip(summary, colors):
    method = row["method"]
    label = method.replace("_VECTOR","").replace("_FGO","").replace("_PF"," + PF")
    labels.append(label)
    grid.append([routes[method, names[r]] for r in TEST])
    cells = [label]
    for key in ["mean_abs_m","median_m","ape_rmse_m","rpe1_rmse_m","rpe10_rmse_m"]:
        cells.append(f"{float(row[key]):.2f}±{float(row[key+'_sd']):.2f}".replace(".",","))
    tex.append(" & ".join(cells) + r"\\")
    errors = []
    for r in runs:
        if r["method"] != method:
            continue
        base = src / "tum"
        ref = np.loadtxt(base / f"{r['run']}_ref.tum")
        est = np.loadtxt(base / f"{r['run']}_{method}_{r['seed']}.tum")
        np.testing.assert_array_equal(ref[:,0], est[:,0])
        e = np.linalg.norm(ref[:,1:3]-est[:,1:3], axis=1)
        np.testing.assert_allclose(e.mean(), float(r["mean_abs_m"]))
        errors.extend(e)
    x = np.sort(errors)
    assert len(x) == 3*6718
    rate = 100*np.mean(x<=10)
    np.testing.assert_allclose(rate, float(row["within10_pct"]))
    ax.step(x,100*np.arange(1,len(x)+1)/len(x),where="post",color=color,lw=2.4,
            label=label + f"   {rate:.1f} %".replace(".",","))
(out/"methods.tex").write_text("\n".join(tex)+"\n", encoding="utf-8")
ax.set_xscale("log")
ticks = [0.5,1,2,5,10,20,50,100,200,500,1000]
ax.set_xticks(ticks,[str(t).replace(".",",") for t in ticks])
ax.set(xlim=(.5,1000),ylim=(0,102),xlabel="Порог ошибки, м",ylabel="Доля оценок, %")
ax.axvline(10,ls="--",color="#475569")
ax.grid(alpha=.2)
ax.legend(title="В пределах 10 м",loc="lower right",fontsize=10,framealpha=1)
fig.savefig(out/"errors.png",dpi=220)
fig, ax = plt.subplots(figsize=(10,3.15),layout="constrained")
ax.imshow(np.log10(grid),cmap="Blues",aspect="auto",vmin=.15,vmax=2)
ax.set_xticks(range(len(TEST)),TEST)
ax.xaxis.tick_top()
ax.set_yticks(range(5),labels)
ax.tick_params(length=0,pad=8)
for spine in ax.spines.values():
    spine.set_visible(False)
for i,j in np.ndindex(np.shape(grid)):
    v=grid[i][j]
    ax.text(j,i,f"{v:.2f}".replace(".",","),ha="center",va="center",
            color="white" if v>15 else "#102c46",weight="bold" if i==np.argmin(np.array(grid)[:,j]) else "normal")
fig.savefig(out/"routes.png",dpi=220)
