#!/usr/bin/env bash
# Putaran 2 (setelah putaran 1 di run_percobaan.sh). Pemilihan checkpoint sama: skor validasi sd198+scin.
set -e
PY=${PY:-python}
COMMON="--arch convnext_tiny.fb_in22k --split ProjectML_Kulit/results_gabungan/split.csv
  --classes ProjectML_Kulit/results_gabungan/classes.json --select-sources sd198 scin"
# dua pengaturan terbaik putaran 1 digabung: seed 4 + bobot SD-198 x2
"$PY" train/train.py $COMMON --name convnext_tiny_gabsel_w2_s4 --seed 4 --sd198-weight 2
# menarget tinea dan psoriasis (lemah pada foto ponsel): bobot loss x1,5 pada dua kelas itu (acuan: seed 4)
"$PY" train/train.py $COMMON --name convnext_tiny_gabsel_boost_s4 --seed 4 --class-boost "jamur (tinea)=1.5" "psoriasis=1.5"
