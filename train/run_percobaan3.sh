#!/usr/bin/env bash
# Putaran 3: tambah kasus SCIN berbobot 0,3-0,5 (tinea, psoriasis, seboroik) ke data latih saja
# (data/tambah_scin_lemah.py). Satu perubahan = split baru. Resep sama dengan acuan putaran 1,
# jadi dibandingkan berpasangan per seed: gabsel_s2 0,696; gabsel_s3 0,713; gabsel_s4 0,733.
set -e
PY=${PY:-python}
COMMON="--arch convnext_tiny.fb_in22k --split ProjectML_Kulit/results_gabungan_plus/split.csv
  --classes ProjectML_Kulit/results_gabungan_plus/classes.json --select-sources sd198 scin"
for seed in 4 2 3; do
  "$PY" train/train.py $COMMON --name convnext_tiny_plus_s$seed --seed $seed
done
