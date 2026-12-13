"""Ukur penjaga foto pada foto ponsel asli (SCIN), bukan hanya foto atlas SD-198.

`build_bank.py` hanya menguji penjaga pada SD-198. Skrip ini menjalankan penjaga yang
sama (fitur `convnext_tiny_s2`, k = 5, bank dari 533 foto latih SD-198) pada foto SCIN
dan mencatat berapa yang lolos, diberi peringatan, atau ditolak, serta akurasi model
final pada tiap kelompok itu.

Jalankan dari root repo:
    python ood/uji_scin.py                  # foto uji SCIN (218)
    python ood/uji_scin.py --subset val     # foto validasi SCIN (155)

Bank fitur: dipakai dari models/feature_bank_convnext_tiny_s2.npz bila ada, beserta
ambang di dalamnya. Bila berkas itu tidak ada, bank dibangun ulang dari 533 foto latih
SD-198 (cara yang sama dengan build_bank.py), ambang peringatan dihitung ulang dari
validasi SD-198 dan ambang tolak memakai nilai terdokumentasi di ood/README.md (0,696;
ambang itu butuh set foto bukan kulit yang tidak ada di repo).

Keluaran:
    results/ood/ringkasan_penjaga_scin.csv   (persen per status + akurasi model final)
    results/ood/skor_scin_per_foto.csv       (skor, status, benar/salah tiap foto)

Catatan: ambang ditetapkan dari foto atlas, jadi hasil di sini menunjukkan seberapa
cocok ambang itu untuk foto ponsel. Foto yang ditolak tetap dihitung benar/salahnya
oleh model final supaya terlihat berapa foto baik yang ikut terbuang.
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
from ood.build_bank import ACCEPT_RATE, CLASSES, K, SPLIT, TRANSFORM, WEIGHTS, featurize  # noqa: E402
from ood.gate import BANK_FILE, knn_score, load_bank  # noqa: E402

GABUNGAN_SPLIT = ROOT / "ProjectML_Kulit" / "results_gabungan" / "split.csv"
PREDIKSI_FINAL = ROOT / "results" / "gabungan_baru" / "gabungan_probabilitas_test.csv"
AMBANG_TOLAK_README = 0.696
STATUS = ("lolos", "peringatan", "ditolak")


def load_images(paths):
    return [Image.open(ROOT / p).convert("RGB") for p in paths]


def status_of(score: float, warn: float, reject: float) -> str:
    return STATUS[0] if score <= warn else (STATUS[1] if score <= reject else STATUS[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["test", "val", "train"], default="test")
    ap.add_argument("--out-results", type=Path, default=ROOT / "results" / "ood")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = pd.read_json(CLASSES, typ="series").tolist()
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=len(classes))
    model.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True))
    model = model.to(device).eval()

    loaded = load_bank(BANK_FILE)
    if loaded is not None:
        bank, k, warn, reject = loaded
        asal = f"berkas {BANK_FILE.name}"
    else:
        sd = pd.read_csv(SPLIT)
        bank = featurize(model, load_images(sd[sd["split"] == "train"]["path"]), device)
        k = K
        val = sd[sd["split"] == "val"]
        warn = float(np.quantile(knn_score(featurize(model, load_images(val["path"]), device), bank, k),
                                 ACCEPT_RATE))
        reject = AMBANG_TOLAK_README
        asal = "dibangun ulang dari 533 foto latih SD-198 (berkas bank tidak ada)"
    print(f"bank: {asal}; k={k}; ambang peringatan={warn:.4f}; ambang tolak={reject:.4f}")

    split = pd.read_csv(GABUNGAN_SPLIT)
    part = split[(split["sumber"] == "scin") & (split["split"] == args.subset)].reset_index(drop=True)
    scores = knn_score(featurize(model, load_images(part["path"]), device), bank, k)
    part["skor"] = scores
    part["status"] = [status_of(s, warn, reject) for s in scores]

    if args.subset == "test":
        pred = pd.read_csv(PREDIKSI_FINAL)[["path", "prediksi"]]
        part = part.merge(pred, on="path", how="left")
        part["benar"] = part["prediksi"] == part["kelas"]

    rows = []
    for status in STATUS:
        sub = part[part["status"] == status]
        row = {"subset": args.subset, "status": status, "n": len(sub), "persen": len(sub) / len(part)}
        if "benar" in part:
            row["benar"] = int(sub["benar"].sum())
            row["akurasi_model_final"] = float(sub["benar"].mean()) if len(sub) else float("nan")
        rows.append(row)
    summary = pd.DataFrame(rows)

    args.out_results.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_results / f"ringkasan_penjaga_scin_{args.subset}.csv", index=False)
    cols = ["path", "kelas", "skor", "status"] + (["prediksi", "benar"] if "benar" in part else [])
    part[cols].to_csv(args.out_results / f"skor_scin_per_foto_{args.subset}.csv", index=False)
    print(summary.round(3).to_string(index=False))
    if "benar" in part:
        print("per kelas (status ditolak/peringatan/lolos):")
        print(pd.crosstab(part["kelas"], part["status"]).reindex(columns=list(STATUS), fill_value=0).to_string())


if __name__ == "__main__":
    main()
