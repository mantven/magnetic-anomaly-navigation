#!/bin/sh
set -eu
cd /work
export NAV_SEED="${NAV_SEED:-71}"
case "$NAV_SEED" in *[!0-9]*) echo "Expected a numeric NAV_SEED" >&2; exit 2;; esac
dest="navigation/$NAV_SEED"
if [ -e "$dest" ]; then echo "Output exists: $dest. Preserve it and choose a new seed or output folder." >&2; exit 1; fi
python fusion/extract.py
python ins/train_mag.py
python ins/experiment.py
python ins/rank.py
python closed_loop/bench.py track30 cold30
python multi_eskf/run_bank.py
python multi_eskf/compare.py
mkdir -p "$dest/weights" "$dest/candidates" "$dest/single" "$dest/bank"
cp ins/mag.pt ins/scale.npz ins/new_full.pt ins/new_margin.npy "$dest/weights/"
cp ins/results/*.csv "$dest/candidates/"
cp closed_loop/results/*.csv "$dest/single/"
cp multi_eskf/results/*.csv "$dest/bank/"
python study/score_bank.py
cp study/results/bank_evo.csv "$dest/"
mkdir -p "$dest/tum"
cp study/results/tum/bank_*.tum "$dest/tum/"
echo "Saved $dest"
