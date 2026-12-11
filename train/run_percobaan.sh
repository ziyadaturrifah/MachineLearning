#!/usr/bin/env bash
# Percobaan training dataset gabungan. Satu percobaan = satu perubahan dari acuan.
# Semua memakai aturan pemilihan checkpoint yang sama: rata-rata macro-F1 validasi
# SD-198 dan SCIN. Data uji tidak dipakai. Ambang pakai model baru: skor > 0,718.
set -e
PY=${PY:-python}
COMMON="--arch convnext_tiny.fb_in22k --split ProjectML_Kulit/results_gabungan/split.csv
  --classes ProjectML_Kulit/results_gabungan/classes.json --select-sources sd198 scin"
# acuan (ulang convnext_tiny_gab_s2, tetapi dengan pemilihan checkpoint dari skor gabungan)
"$PY" train/train.py $COMMON --name convnext_tiny_gabsel_s2 --seed 2
# satu perubahan per percobaan:
"$PY" train/train.py $COMMON --name convnext_tiny_gabsel_s3 --seed 3
"$PY" train/train.py $COMMON --name convnext_tiny_gabsel_s4 --seed 4
"$PY" train/train.py $COMMON --name convnext_tiny_gabsel_w2_s2 --seed 2 --sd198-weight 2
"$PY" train/train.py $COMMON --name convnext_tiny_gabsel_288_s2 --seed 2 --img-size 288
