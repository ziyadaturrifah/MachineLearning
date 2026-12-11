"""Uji penjaga foto pada foto uji data gabungan, per sumber.

Untuk tiap foto uji dihitung keputusan penjaga (lolos / peringatan / ditolak) dan
dibandingkan dengan prediksi model final (gabungan 3 ConvNeXt-Tiny). Dengan begitu
terlihat berapa foto asli yang ditolak padahal akan ditebak benar.

Jalankan dari root repo:
    python ood/uji_per_sumber.py
    python ood/uji_per_sumber.py --bank <bank lama>.npz --out results/ood/bank_sd198_lama/penjaga_per_sumber.csv

Keluaran: results/ood/penjaga_per_sumber.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ood.build_bank import TRANSFORM, WEIGHTS  # noqa: E402
from ood.gate import BANK_FILE, embed, knn_score, load_bank  # noqa: E402

SPLIT = ROOT / "ProjectML_Kulit" / "results_gabungan" / "split.csv"
PREDICTIONS = ROOT / "results" / "gabungan_baru" / "gabungan_probabilitas_test.csv"
STATUSES = ("lolos", "peringatan", "ditolak")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", type=Path, default=BANK_FILE)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "ood" / "penjaga_per_sumber.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=4)
    model.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True))
    model = model.to(device).eval()
    bank, k, warn, reject = load_bank(args.bank)

    split = pd.read_csv(SPLIT)
    test = split[split["split"] == "test"].merge(pd.read_csv(PREDICTIONS)[["path", "prediksi"]], on="path")
    scores = []
    for i in range(0, len(test), 32):
        batch = torch.stack([TRANSFORM(Image.open(ROOT / p).convert("RGB")) for p in test["path"].iloc[i:i + 32]])
        scores.append(knn_score(embed(model, batch.to(device)), bank, k))
    test["skor"] = np.concatenate(scores)
    test["status"] = np.where(test["skor"] > reject, "ditolak", np.where(test["skor"] > warn, "peringatan", "lolos"))
    test["benar"] = test["prediksi"] == test["kelas"]

    rows = []
    for source, part in list(test.groupby("sumber", sort=False)) + [("semua", test)]:
        for status in STATUSES:
            chosen = part[part["status"] == status]
            rows.append({"sumber": source, "status": status, "n": len(chosen), "dari": len(part),
                         "persen": round(100 * len(chosen) / len(part), 1),
                         "ditebak_benar": int(chosen["benar"].sum())})
    summary = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out, index=False)
    print(f"bank={args.bank.name}, k={k}, ambang peringatan={warn:.4f}, ambang tolak={reject:.4f}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
