"""Bandingkan varian peningkatan kecerahan (Mode A) pada data VALIDASI.

Dipakai untuk memutuskan apakah CLAHE ikut dipakai di quality.enhance,
tanpa melihat test set.

Varian:
  - gelap               : foto digelapkan, tanpa perbaikan
  - gamma_L + CLAHE     : koreksi gamma kanal L (LAB) lalu CLAHE
  - gamma_L             : koreksi gamma kanal L saja (bawaan quality.enhance)

Jalankan dari root repo:
    python eval/compare_enhance.py --weights-dir models --model convnext_tiny
Keluaran: results/v2_val/perbandingan_enhance.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import evaluate as E  # noqa: E402
from quality import quality as q  # noqa: E402


def enhance_with(img, use_clahe: bool):
    old = q.USE_CLAHE
    q.USE_CLAHE = use_clahe
    try:
        return q.enhance(img)
    finally:
        q.USE_CLAHE = old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--model", default="convnext_tiny")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "v2_val" / "perbandingan_enhance.csv")
    args = ap.parse_args()

    frame = pd.read_csv(E.DEFAULT_SPLIT)
    val = frame[frame["split"] == "val"]
    y = val["y"].to_numpy()
    images = [Image.open(ROOT / p).convert("RGB") for p in val["path"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = E.load_model(args.model, args.weights_dir / f"{args.model}_best.pt", 4, device)

    def acc(imgs):
        return float((E.predict_probs(model, imgs, 224, device).argmax(1) == y).mean())

    rows = [{"faktor_gelap": 1.0, "varian": "asli", "akurasi_val": acc(images)}]
    for factor in E.DARKEN_FACTORS:
        dark = [E.darken(im, factor) for im in images]
        rows.append({"faktor_gelap": factor, "varian": "gelap", "akurasi_val": acc(dark)})
        rows.append({"faktor_gelap": factor, "varian": "gamma_L + CLAHE",
                     "akurasi_val": acc([enhance_with(im, True) for im in dark])})
        rows.append({"faktor_gelap": factor, "varian": "gamma_L",
                     "akurasi_val": acc([enhance_with(im, False) for im in dark])})
    out = pd.DataFrame(rows).assign(model=args.model, n=len(y))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.pivot_table(index="faktor_gelap", columns="varian", values="akurasi_val").round(3))


if __name__ == "__main__":
    main()
