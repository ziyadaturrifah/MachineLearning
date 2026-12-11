#!/usr/bin/env bash
# Putaran 4: tambah seed untuk dua resep terbaik putaran 1-2 (bobot SD-198 x2 dan bobot loss tinea+psoriasis x1,5)
# supaya gabungan bisa berupa rata-rata semua model (tanpa memilih subset dari banyak kombinasi).
set -e
PY=${PY:-python}
COMMON="--arch convnext_tiny.fb_in22k --split ProjectML_Kulit/results_gabungan/split.csv
  --classes ProjectML_Kulit/results_gabungan/classes.json --select-sources sd198 scin"
"$PY" train/train.py $COMMON --name convnext_tiny_gabsel_boost_s2 --seed 2 --class-boost "jamur (tinea)=1.5" "psoriasis=1.5"
"$PY" train/train.py $COMMON --name convnext_tiny_gabsel_boost_s3 --seed 3 --class-boost "jamur (tinea)=1.5" "psoriasis=1.5"
"$PY" train/train.py $COMMON --name convnext_tiny_gabsel_w2_s3 --seed 3 --sd198-weight 2
