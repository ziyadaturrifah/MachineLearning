"""Hitung ambang kecerahan dan ketajaman dari data, bukan tebakan.

Sumber data:
  1. Foto train SD-198 (dianggap foto "normal").
  2. Versi buatan dari foto yang sama: digelapkan (kecerahan dikali 0,2-0,45)
     dan diburamkan (Gaussian blur sigma 4-8 pada resolusi analisis).
  3. Opsional: foto ponsel milik sendiri di quality/samples/{ok,dark,blurry}/.

Keluaran: results/quality_calibration.csv, results/quality_calibration.png,
dan ringkasan ambang yang memisahkan ketiga kelompok.

Jalankan dari root repo:
    python quality/calibrate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quality import quality as q  # noqa: E402

SPLIT = ROOT / "ProjectML_Kulit" / "results_sd198_cleaned" / "split.csv"
SAMPLES = ROOT / "quality" / "samples"
OUT = ROOT / "results"
RNG = np.random.default_rng(42)


def darken(rgb: np.ndarray, factor: float) -> np.ndarray:
    return np.clip(rgb.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def blur(rgb: np.ndarray, sigma: float) -> np.ndarray:
    small = q._resize_for_analysis(rgb)
    return cv2.GaussianBlur(small, (0, 0), sigma)


def main() -> None:
    frame = pd.read_csv(SPLIT)
    frame = frame[frame["split"] == "train"]
    rows = []
    for path in frame["path"]:
        rgb = np.asarray(Image.open(ROOT / path).convert("RGB"))
        b, s = q.measure(rgb)
        rows.append(("dataset", "ok", b, s))
        b, s = q.measure(darken(rgb, RNG.uniform(0.2, 0.45)))
        rows.append(("buatan", "dark", b, s))
        b, s = q.measure(blur(rgb, RNG.uniform(4, 8)))
        rows.append(("buatan", "blurry", b, s))

    for label in ("ok", "dark", "blurry"):
        folder = SAMPLES / label
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    b, s = q.measure(path)
                    rows.append(("ponsel", label, b, s))

    data = pd.DataFrame(rows, columns=["sumber", "label", "brightness", "sharpness"])
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT / "quality_calibration.csv", index=False)

    summary = data.groupby(["sumber", "label"])[["brightness", "sharpness"]].describe(
        percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]
    )
    print(summary.round(1).T.to_string())

    ok = data[data["label"] == "ok"]
    dark = data[data["label"] == "dark"]
    blurry = data[data["label"] == "blurry"]
    print("\nPersentil 1% kecerahan foto normal :", round(ok["brightness"].quantile(0.01), 1))
    print("Persentil 99% kecerahan foto gelap :", round(dark["brightness"].quantile(0.99), 1))
    print("Persentil 1% ketajaman foto normal :", round(ok["sharpness"].quantile(0.01), 1))
    print("Persentil 99% ketajaman foto buram :", round(blurry["sharpness"].quantile(0.99), 1))

    for name, thr_b, thr_s in [("ambang saat ini", q.DARK_THRESHOLD, q.BLUR_THRESHOLD)]:
        pred = np.where(data["brightness"] < thr_b, "dark",
                        np.where(data["sharpness"] < thr_s, "blurry", "ok"))
        acc = (pred == data["label"]).mean()
        print(f"\n{name}: DARK={thr_b}, BLUR={thr_s} -> status benar {acc:.1%}")
        print(pd.crosstab(data["label"], pred, rownames=["label"], colnames=["status"]))

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for label, color in (("ok", "tab:green"), ("dark", "tab:gray"), ("blurry", "tab:orange")):
        part = data[data["label"] == label]
        ax.scatter(part["brightness"], part["sharpness"] + 1, s=6, alpha=0.4, c=color, label=label)
    ax.axvline(q.DARK_THRESHOLD, ls="--", c="k", lw=1)
    ax.axhline(q.BLUR_THRESHOLD + 1, ls=":", c="k", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("Kecerahan (rata-rata kanal V, 0-255)")
    ax.set_ylabel("Ketajaman (variansi Laplacian + 1, log)")
    ax.set_title("Kalibrasi ambang kualitas foto")
    ax.legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(OUT / "quality_calibration.png", dpi=150)
    print(f"\nTersimpan: {OUT / 'quality_calibration.csv'} dan quality_calibration.png")


if __name__ == "__main__":
    main()
