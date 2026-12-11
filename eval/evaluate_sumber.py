"""Bandingkan model per sumber data uji (SD-198, SCIN foto ponsel, Fitzpatrick17k).

Contoh (dari root repo):
    python eval/evaluate_sumber.py --models convnext_tiny_s2 convnext_tiny_gab_s2
Keluaran: results/gabungan/perbandingan_per_sumber.csv, probabilitas per foto,
dan uji McNemar antar model per sumber.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import (ROOT, bootstrap_macro_f1, load_model, mcnemar_exact,  # noqa: E402
                      model_spec, predict_probs, wilson)

SPLIT = ROOT / "ProjectML_Kulit" / "results_gabungan" / "split.csv"
CLASSES = ROOT / "ProjectML_Kulit" / "results_gabungan" / "classes.json"
OUT = ROOT / "results" / "gabungan"
NAMA_SUMBER = {"sd198": "SD-198", "scin": "SCIN (foto ponsel)", "fitzpatrick17k": "Fitzpatrick17k"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--ensemble", nargs="+", default=None,
                    help="tambahkan baris 'gabungan' = rata-rata probabilitas model-model ini")
    ap.add_argument("--weights-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--out", type=Path, default=OUT, help="folder keluaran (default results/gabungan)")
    args = ap.parse_args()
    out = args.out
    classes = json.loads(CLASSES.read_text(encoding="utf-8"))
    test = pd.read_csv(SPLIT).query("split == 'test'").reset_index(drop=True)
    images = []
    for p in test["path"]:
        with Image.open(ROOT / p) as im:
            images.append(im.convert("RGB"))
    y = test["y"].to_numpy()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out.mkdir(parents=True, exist_ok=True)
    preds, rows = {}, []
    cache = {}
    names = list(args.models) + (["gabungan"] if args.ensemble else [])
    for name in names:
        if name == "gabungan":
            probs = np.mean([cache[n] for n in args.ensemble], axis=0)
        else:
            arch, size = model_spec(name, 224)
            model = load_model(arch, args.weights_dir / f"{name}_best.pt", len(classes), device)
            probs = predict_probs(model, images, size, device)
            del model
            torch.cuda.empty_cache()
        cache[name] = probs
        preds[name] = probs.argmax(1)
        frame = test[["path", "sumber", "kelas"]].copy()
        frame[classes] = probs
        frame["prediksi"] = [classes[i] for i in preds[name]]
        frame.to_csv(out / f"{name}_probabilitas_test.csv", index=False)
        groups = [("semua", np.ones(len(test), bool))] + [
            (s, (test["sumber"] == s).to_numpy()) for s in NAMA_SUMBER]
        for sumber, m in groups:
            k, n = int((preds[name][m] == y[m]).sum()), int(m.sum())
            lo, hi = wilson(k, n)
            f1 = f1_score(y[m], preds[name][m], average="macro", labels=sorted(set(y[m])))
            flo, fhi = bootstrap_macro_f1(y[m], preds[name][m])
            rows.append(dict(model=name, sumber=NAMA_SUMBER.get(sumber, "Semua"), n=n, benar=k,
                             akurasi=k / n, akurasi_ci=f"{lo:.3f}-{hi:.3f}",
                             macro_f1=f1, macro_f1_ci=f"{flo:.3f}-{fhi:.3f}"))
    table = pd.DataFrame(rows)
    table.to_csv(out / "perbandingan_per_sumber.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if len(names) >= 2:
        a, b = names[0], names[-1]
        tests = []
        for s in ["semua", *NAMA_SUMBER]:
            m = np.ones(len(test), bool) if s == "semua" else (test["sumber"] == s).to_numpy()
            ca, cb = preds[a][m] == y[m], preds[b][m] == y[m]
            tests.append(dict(sumber=NAMA_SUMBER.get(s, "Semua"), model_a=a, model_b=b,
                              hanya_a_benar=int((ca & ~cb).sum()), hanya_b_benar=int((~ca & cb).sum()),
                              p_mcnemar=mcnemar_exact(ca, cb)[2]))
        mc = pd.DataFrame(tests)
        mc.to_csv(out / "perbandingan_mcnemar.csv", index=False)
        print(mc.to_string(index=False))


if __name__ == "__main__":
    main()
