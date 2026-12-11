"""Gabungkan SD-198 (4 kelas) dengan foto SCIN dan Fitzpatrick17k.

Data SD-198 dan pembagiannya TIDAK diubah, supaya hasil lama tetap bisa
dibandingkan. Foto tambahan:
  - SCIN (foto ponsel, Google Research & Stanford, JAMA Netw Open 2024):
    kasus yang diagnosis teratas dermatolognya salah satu dari 4 kelas dengan
    bobot >= 0,5. Dibagi per KASUS (satu orang tidak muncul di dua bagian):
    65% train, 15% val, 20% test.
  - Fitzpatrick17k (foto atlas, Groh et al. 2021): seborrheic dermatitis,
    eczema, dyshidrotic eczema, psoriasis (tidak ada tinea). 70/15/15 per foto.
Setiap foto dicek bisa dibuka, diperkecil (sisi terpanjang 1024 px, JPEG), dan
dibuang jika hampir kembar (dHash 16x16, jarak Hamming <= 20) dengan foto
SD-198 mana pun atau foto tambahan lain dari kelompok berbeda.

Jalankan dari root repo:
    python data/prepare_gabungan.py --labels <folder csv label> --raw <folder foto unduhan>
Keluaran:
    ProjectML_Kulit/images_ext/<sumber>/<kelas>/*.jpg     (jangan di-commit)
    ProjectML_Kulit/results_gabungan/split.csv, classes.json, ringkasan_data.csv,
    dibuang.csv
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SD_DIR = ROOT / "ProjectML_Kulit" / "results_sd198_cleaned"
OUT_IMG = ROOT / "ProjectML_Kulit" / "images_ext"
OUT_DIR = ROOT / "ProjectML_Kulit" / "results_gabungan"
MAX_SIDE = 1024
HAMMING = 20
SEED = 42


def dhash(image: Image.Image) -> np.ndarray:
    g = np.asarray(image.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel())


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.bitwise_xor(a[None, :], b), axis=1).sum(1)


def save_small(src: Path, dest: Path):
    with Image.open(src) as im:
        im.load()
        im = im.convert("RGB")
    if min(im.size) < 100:
        raise ValueError("terlalu kecil")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, quality=92)
    return im


def split_groups(frame: pd.DataFrame, group_col: str, fractions: dict, rng) -> pd.Series:
    """Bagi per kelompok (kasus) dengan proporsi per kelas."""
    out = pd.Series(index=frame.index, dtype=object)
    for _, part in frame.groupby("kelas"):
        groups = part[group_col].drop_duplicates().to_numpy()
        rng.shuffle(groups)
        n = len(groups)
        n_test = max(1, round(n * fractions["test"]))
        n_val = max(1, round(n * fractions["val"]))
        assign = {g: "test" for g in groups[:n_test]}
        assign.update({g: "val" for g in groups[n_test:n_test + n_val]})
        assign.update({g: "train" for g in groups[n_test + n_val:]})
        out.loc[part.index] = part[group_col].map(assign)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    classes = json.loads((SD_DIR / "classes.json").read_text(encoding="utf-8"))

    sd = pd.read_csv(SD_DIR / "split.csv")
    sd["sumber"], sd["kelompok"], sd["fst"] = "sd198", sd["filename"], ""
    sd_hash = np.stack([dhash(Image.open(ROOT / p)) for p in sd["path"]])

    if OUT_IMG.exists():
        shutil.rmtree(OUT_IMG)
    rows, dropped = [], []

    scin = pd.read_csv(args.labels / "scin_pilihan.csv")
    for _, r in scin.iterrows():
        src = args.raw / "scin" / Path(r["path"]).name
        name = Path(r["path"]).stem + ".jpg"
        rows.append(dict(src=src, sumber="scin", kelas=r["kelas"], label_asli=f"SCIN bobot {r['bobot']:.2f}",
                         filename=name, kelompok=f"scin_{r['case_id']}", fst=str(r["fst"])))
    fitz = pd.read_csv(args.labels / "fitz_pilihan.csv")
    for _, r in fitz.iterrows():
        rows.append(dict(src=args.raw / "fitz" / f"{r['md5hash']}.jpg", sumber="fitzpatrick17k", kelas=r["kelas"],
                         label_asli=r["label"], filename=f"{r['md5hash']}.jpg", kelompok=f"fitz_{r['md5hash']}",
                         fst=str(r["fitzpatrick_scale"])))

    kept, hashes = [], []
    for r in rows:
        if not r["src"].is_file():
            dropped.append({**r, "alasan": "tidak terunduh"})
            continue
        dest = OUT_IMG / r["sumber"] / r["kelas"] / r["filename"]
        try:
            im = save_small(r["src"], dest)
        except Exception as e:  # file rusak / bukan gambar
            dropped.append({**r, "alasan": f"rusak: {type(e).__name__}"})
            continue
        h = dhash(im)
        if (hamming(h, sd_hash) <= HAMMING).any():
            dropped.append({**r, "alasan": "kembar dengan SD-198"}); dest.unlink(); continue
        if hashes:
            close = np.where(hamming(h, np.stack(hashes)) <= HAMMING)[0]
            if any(kept[i]["kelompok"] != r["kelompok"] for i in close):
                dropped.append({**r, "alasan": "kembar dengan foto tambahan lain"}); dest.unlink(); continue
        r["path"] = dest.relative_to(ROOT).as_posix()
        kept.append(r); hashes.append(h)

    ext = pd.DataFrame(kept)
    ext["split"] = ""
    for sumber, frac in (("scin", {"test": 0.20, "val": 0.15}), ("fitzpatrick17k", {"test": 0.15, "val": 0.15})):
        m = ext["sumber"] == sumber
        ext.loc[m, "split"] = split_groups(ext[m], "kelompok", frac, rng)
    ext["y"] = ext["kelas"].map(classes.index)
    ext["ok"] = True

    cols = ["path", "kelas", "label_asli", "filename", "y", "ok", "split", "sumber", "kelompok", "fst"]
    full = pd.concat([sd[cols], ext[cols]], ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    full.to_csv(OUT_DIR / "split.csv", index=False)
    (OUT_DIR / "classes.json").write_text(json.dumps(classes, ensure_ascii=False), encoding="utf-8")
    summary = full.pivot_table(index=["sumber", "split"], columns="kelas", values="path", aggfunc="count", fill_value=0)
    summary.to_csv(OUT_DIR / "ringkasan_data.csv")
    pd.DataFrame(dropped).drop(columns="src").to_csv(OUT_DIR / "dibuang.csv", index=False)
    print(summary.to_string())
    print("\nDibuang:", pd.DataFrame(dropped).groupby(["sumber", "alasan"]).size().to_string() if dropped else 0)


if __name__ == "__main__":
    main()
