"""Cek apakah model "curang" dengan membaca strip keterangan/watermark.

Semua foto SD-198 punya strip keterangan di bagian bawah (sekitar 6% tinggi
gambar, berisi nama situs sumber). Jika model memakai strip itu sebagai jalan
pintas, akurasinya akan turun saat strip ditutup, dan model akan tetap bisa
menebak dari strip saja.

Empat kondisi pada data validasi dan uji:
  asli            : foto apa adanya
  strip ditutup   : 8% bawah diisi abu-abu
  strip dipotong  : 8% bawah dibuang
  hanya strip     : model hanya melihat 8% bawah (tebakan acak ~25%)

Jalankan dari root repo:
    python eval/check_watermark.py --model convnext_tiny
Keluaran: results/v2/cek_watermark.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import evaluate as E  # noqa: E402

STRIP = 0.08


def cover(im):
    a = np.asarray(im).copy()
    a[int(a.shape[0] * (1 - STRIP)):] = 127
    return Image.fromarray(a)


def cut(im):
    return im.crop((0, 0, im.width, int(im.height * (1 - STRIP))))


def strip_only(im):
    return im.crop((0, int(im.height * (1 - STRIP)), im.width, im.height))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--model", default="convnext_tiny")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "v2" / "cek_watermark.csv")
    args = ap.parse_args()

    arch, size = E.model_spec(args.model, 224)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = E.load_model(arch, args.weights_dir / f"{args.model}_best.pt", 4, device)
    frame = pd.read_csv(E.DEFAULT_SPLIT)

    rows = []
    for subset in ("val", "test"):
        part = frame[frame["split"] == subset]
        y = part["y"].to_numpy()
        images = [Image.open(ROOT / p).convert("RGB") for p in part["path"]]
        for cond, fn in (("asli", lambda im: im), ("strip ditutup", cover),
                         ("strip dipotong", cut), ("hanya strip", strip_only)):
            pred = E.predict_probs(model, [fn(im) for im in images], size, device).argmax(1)
            k = int((pred == y).sum())
            lo, hi = E.wilson(k, len(y))
            rows.append({"model": args.model, "subset": subset, "kondisi": cond, "n": len(y),
                         "akurasi": k / len(y), "ci_low": lo, "ci_high": hi})
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
