"""Compare existing TUM exports without retraining or aligning estimates."""
import argparse
from pathlib import Path
from itertools import count

import numpy as np
from evo.core import metrics
from evo.tools.settings import SETTINGS

SETTINGS.plot_backend = "Agg"
SETTINGS.plot_xyz_realistic = False
from evo.tools import file_interface, plot
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from repeatability.common import names, TEST

ROOT = Path(__file__).resolve().parent / "results"
COLORS = {"NCC": "#ad4915", "STGRL": "#1661ae",
          "NCC_FGO": "#893a9e", "STGRL_FGO": "#00765f",
          "NCC_PF_FGO": "#996700", "STGRL_PF_FGO": "#335562"}


def load(run, seed):
    base = ROOT / "tum"
    route = names[run]
    paths = {"Эталон": base / f"{route}_ref.tum"}
    paths.update({m: base / f"{route}_{m}_{seed}.tum" for m in COLORS})
    tracks = {m: file_interface.read_tum_trajectory_file(str(p)) for m,p in paths.items()}
    ref = tracks["Эталон"]
    offset = ref.positions_xyz[0].copy()
    shift = np.eye(4)
    shift[:3,3] = -offset
    for m,tr in tracks.items():
        np.testing.assert_array_equal(ref.timestamps, tr.timestamps, err_msg=m)
        tr.transform(shift)
    return tracks


def measure(ref, tr, delta):
    relation = metrics.PoseRelation.translation_part
    metric = (metrics.RPE(relation, delta=delta, delta_unit=metrics.Unit.frames,
                          all_pairs=True) if delta else metrics.APE(relation))
    metric.process_data((ref, tr))
    return metric.error


def draw(run, seed):
    tracks = load(run, seed)
    ref = tracks["Эталон"]
    fig = plt.figure(figsize=(18,13), layout="constrained")
    grid = fig.add_gridspec(4, 4, height_ratios=[1,1,1,1.05])
    fig.suptitle(f"{run}   /   {names[run]}     •     seed {seed}     •     {len(ref.timestamps)} точек",
                 fontsize=17, weight="bold")
    overview = fig.add_subplot(grid[:3,:2])
    overview.set_title("Все методы и эталон", weight="bold")
    panels = [fig.add_subplot(grid[i//2,2+i%2]) for i in range(len(COLORS))]
    bottom = grid[3,:].subgridspec(1,3)
    errors = [fig.add_subplot(bottom[j]) for j in range(3)]
    for ax,(method,color) in zip(panels,COLORS.items()):
        tr = tracks[method]
        for target in (overview,ax):
            plot.traj(target, plot.PlotMode.xy, tr, color=color, alpha=.68)
            target.lines[-1].set(linewidth=.85, label=method.replace("_"," + "))
        for target,delta in zip(errors,(0,1,10)):
            e = np.sort(measure(ref,tr,delta))
            target.step(e,100*np.arange(1,len(e)+1)/len(e),where="post",color=color,lw=2)
            if delta == 0:
                ax.set_title(f"{method.replace('_VECTOR_FGO','_FGO').replace('_VECTOR_PF','_PF').replace('_',' + ')}   ·   медиана {np.median(e):.1f} м",
                             color=color, fontsize=11, weight="bold")
    for ax in [overview,*panels]:
        plot.traj(ax,plot.PlotMode.xy,ref,style="--",color="#151f29")
        ax.lines[-1].set(linewidth=1.6,label="Эталон")
        ax.set_aspect("equal",adjustable="box")
        ax.set_xlabel("X, м")
        ax.set_ylabel("Y, м")
        ax.tick_params(labelsize=8)
    fig.legend(*overview.get_legend_handles_labels(),loc="outside lower center",ncol=4,fontsize=11)
    for ax,title in zip(errors,("APE","RPE за 1 шаг","RPE за 10 шагов")):
        ax.set_xscale("symlog",linthresh=1)
        ax.set(xlim=(0,None),ylim=(0,101),xlabel="Ошибка, м",ylabel="Доля ошибок ≤ X, %")
        ax.set_title(title,weight="bold")
        ax.axhline(50,color="gray",ls=":",lw=1)
    return fig


def main():
    global ROOT, COLORS
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--implicit", action="store_true")
    mode.add_argument("--maps", action="store_true")
    mode.add_argument("--vector", action="store_true")
    mode.add_argument("--ablation", action="store_true")
    parser.add_argument("--seed",type=int,nargs="+",choices=[17,42,71],default=[71])
    args = parser.parse_args()
    if args.vector:
        ROOT = ROOT / "vector"
        COLORS = {"NCC_VECTOR_FGO":"#ad4915", "NIM_VECTOR_FGO":"#893a9e", "STGRL_FGO":"#1661ae",
                  "NCC_VECTOR_PF_FGO":"#00846a", "STGRL_PF_FGO":"#cd2749"}
    if args.ablation:
        ROOT = ROOT / "ablation"
        COLORS = {"NCC_SCALAR":"#ad4915", "NIM_SCALAR":"#893a9e", "NCC_VECTOR":"#1661ae",
                  "NIM_VECTOR":"#00765f", "STGRL":"#cd2749"}
    if args.maps:
        ROOT = ROOT / "maps"
        COLORS = {"NCC":"#ad4915", "NCC_FGO":"#893a9e", "NIM":"#cd2749",
                  "NIM_FGO":"#006565", "STGRL":"#1661ae", "STGRL_FGO":"#407925"}
    if args.implicit:
        ROOT = ROOT / "implicit"
        COLORS = {k:v for k,v in COLORS.items() if k.endswith("_FGO")}
        COLORS["NIM_FGO"] = "#d42b48"
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.facecolor":"#f6f8fa",
                         "axes.grid":True,"grid.color":"#dce2e8","grid.linewidth":.6})
    for seed in args.seed:
        # Reserve a fresh directory even when a Windows viewer locks prior files.
        for i in count():
            folder = ROOT / "plots" / (str(seed) if i == 0 else f"{seed}_{i}")
            try:
                folder.mkdir(parents=True)
                break
            except FileExistsError:
                continue
        print(f"Output: {folder}", flush=True)
        with PdfPages(folder / "comparison.pdf") as pdf:
            for run in TEST:
                fig = draw(run,seed)
                fig.savefig(folder / f"{run}.png",dpi=180)
                pdf.savefig(fig)
                plt.close(fig)
                print(seed,run,flush=True)


if __name__ == "__main__":
    main()
