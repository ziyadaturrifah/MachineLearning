"""Nilai model dan kombinasinya HANYA di data validasi (data uji tidak disentuh).

Skor pemilihan = rata-rata macro-F1 validasi SD-198 dan SCIN (sama dengan
`train.py --select-sources sd198 scin`). Semua kombinasi rata-rata probabilitas
dari model yang diberikan ikut dihitung.

Contoh (dari root repo):
    python eval/val_gabungan.py --models convnext_tiny_s2 convnext_tiny_gab_s2 --tag awal
Keluaran: results/gabungan/validasi_<tag>.csv (satu baris per model/kombinasi).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import ROOT, load_model, model_spec, predict_probs  # noqa: E402

SPLIT = ROOT / "ProjectML_Kulit" / "results_gabungan" / "split.csv"
CLASSES = ROOT / "ProjectML_Kulit" / "results_gabungan" / "classes.json"
OUT = ROOT / "results" / "gabungan"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--weights-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--max-ensemble", type=int, default=3, help="ukuran kombinasi terbesar yang dicoba")
    ap.add_argument("--tag", default="validasi")
    args = ap.parse_args()

    classes = json.loads(CLASSES.read_text(encoding="utf-8"))
    val = pd.read_csv(SPLIT).query("split == 'val'").reset_index(drop=True)
    images = []
    for p in val["path"]:
        with Image.open(ROOT / p) as im:
            images.append(im.convert("RGB"))
    y, src = val["y"].to_numpy(), val["sumber"].to_numpy()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    probs = {}
    for name in args.models:
        arch, size = model_spec(name, 224)
        model = load_model(arch, args.weights_dir / f"{name}_best.pt", len(classes), device)
        probs[name] = predict_probs(model, images, size, device)
        del model
        torch.cuda.empty_cache()

    def score(p):
        pred = p.argmax(1)
        f = {s: f1_score(y[src == s], pred[src == s], average="macro", labels=sorted(set(y[src == s])))
             for s in ("sd198", "scin")}
        per_scin = f1_score(y[src == "scin"], pred[src == "scin"], average=None,
                            labels=list(range(len(classes))), zero_division=0)
        row = dict(f1_sd198=f["sd198"], f1_scin=f["scin"], skor_pilih=(f["sd198"] + f["scin"]) / 2)
        row.update({f"scin_f1_{c}": v for c, v in zip(classes, per_scin)})
        return row

    rows = []
    for k in range(1, min(args.max_ensemble, len(probs)) + 1):
        for combo in itertools.combinations(probs, k):
            rows.append(dict(model="+".join(combo), n_model=k, **score(np.mean([probs[n] for n in combo], axis=0))))
    if len(probs) > args.max_ensemble:  # rata-rata SEMUA model: tanpa memilih subset, jadi tidak optimistis
        rows.append(dict(model=f"SEMUA({len(probs)})", n_model=len(probs),
                         **score(np.mean(list(probs.values()), axis=0))))
    table = pd.DataFrame(rows).sort_values("skor_pilih", ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / f"validasi_{args.tag}.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
