#!/usr/bin/env bash
# Lanjut-latih model final lama (convnext_tiny_s2) dengan dataset gabungan.
# Aturan pemilihan (ditetapkan sebelum training): skor = rata-rata macro-F1
# validasi SD-198 dan SCIN. Pembanding: model lama 0,635; model gabungan baru
# 0,691; rata-rata keduanya (Cara 1) 0,718. Data uji dipakai sekali di akhir.
set -e
PY=${PY:-python}
COMMON="--arch convnext_tiny.fb_in22k --seed 2 --split ProjectML_Kulit/results_gabungan/split.csv
  --classes ProjectML_Kulit/results_gabungan/classes.json --init-from models/convnext_tiny_s2_best.pt
  --head-epochs 0 --epochs 15 --select-sources sd198 scin"
$PY train/train.py $COMMON --name convnext_tiny_lanjut_a --sd198-weight 3 --backbone-lr 3e-5 --head-lr 1e-4
$PY train/train.py $COMMON --name convnext_tiny_lanjut_b --sd198-weight 3 --backbone-lr 6e-5 --head-lr 2e-4
$PY train/train.py $COMMON --name convnext_tiny_lanjut_c --sd198-weight 1.5 --backbone-lr 3e-5 --head-lr 1e-4
