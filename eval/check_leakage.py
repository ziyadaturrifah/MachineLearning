"""Cek kemungkinan kebocoran data antar-split (foto kembar / hampir kembar).

SD-198 tidak menyediakan ID pasien, sehingga foto dari pasien atau lesi yang
sama bisa masuk ke train dan test sekaligus. Skrip ini mencari pasangan foto
yang hampir identik memakai difference hash (dHash 16x16 = 256 bit) dan
menghitung berapa foto test yang punya "kembaran" di train/val.

Jalankan dari root repo:
    python eval/check_leakage.py
Keluaran: results/kebocoran_duplikat.csv dan ringkasan di layar.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "ProjectML_Kulit" / "results_sd198_cleaned" / "split.csv"
OUT = ROOT / "results"
HASH_SIZE = 16
# jarak Hamming (dari 256 bit) yang dianggap "hampir kembar"
NEAR_DUP = 20


def dhash(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((HASH_SIZE + 1, HASH_SIZE), Image.LANCZOS), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).ravel()


def main():
    frame = pd.read_csv(SPLIT)
    hashes = np.stack([dhash(ROOT / p) for p in frame["path"]])
    # jarak Hamming semua pasangan
    dist = (hashes[:, None, :] != hashes[None, :, :]).sum(-1)
    np.fill_diagonal(dist, 10_000)

    rows = []
    split = frame["split"].to_numpy()
    for i in range(len(frame)):
        for j in range(i + 1, len(frame)):
            if dist[i, j] <= NEAR_DUP:
                rows.append({
                    "foto_a": frame["filename"].iat[i], "split_a": split[i], "kelas_a": frame["kelas"].iat[i],
                    "foto_b": frame["filename"].iat[j], "split_b": split[j], "kelas_b": frame["kelas"].iat[j],
                    "jarak_hamming": int(dist[i, j]),
                })
    pairs = pd.DataFrame(rows, columns=["foto_a", "split_a", "kelas_a", "foto_b", "split_b",
                                        "kelas_b", "jarak_hamming"])
    OUT.mkdir(exist_ok=True)
    pairs.sort_values("jarak_hamming").to_csv(OUT / "kebocoran_duplikat.csv", index=False)

    test_idx = np.where(split == "test")[0]
    other_idx = np.where(split != "test")[0]
    nearest = dist[np.ix_(test_idx, other_idx)].min(1)
    n_leak = int((nearest <= NEAR_DUP).sum())
    cross = pairs[pairs["split_a"] != pairs["split_b"]]
    print(f"Pasangan hampir kembar (jarak <= {NEAR_DUP}/256): {len(pairs)}, "
          f"lintas split: {len(cross)}, beda label: {int((pairs['kelas_a'] != pairs['kelas_b']).sum())}")
    print(f"Foto test yang punya kembaran di train/val: {n_leak} dari {len(test_idx)} "
          f"({n_leak / len(test_idx):.1%})")
    print(f"Tersimpan: {OUT / 'kebocoran_duplikat.csv'}")
    pd.DataFrame({"filename": frame["filename"].iloc[test_idx].to_numpy(),
                  "jarak_terdekat_ke_train_val": nearest}) \
        .to_csv(OUT / "kebocoran_jarak_test.csv", index=False)


if __name__ == "__main__":
    main()
