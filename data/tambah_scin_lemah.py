"""Tambah kasus SCIN berbobot 0,3-0,5 (tinea, psoriasis, dermatitis seboroik) HANYA ke data latih.

Alasan: tinea dan psoriasis pada foto ponsel adalah kelas paling lemah, dan SCIN
memiliki kasus yang diagnosis teratasnya salah satu kelas itu tetapi bobot
dermatolognya 0,3-0,5, sehingga belum dipakai (ambang awal >= 0,5). Label ini lebih
berisik daripada yang sudah dipakai. Eksim tidak ditambah (sudah banyak).

Pengaman:
  - kasus yang sudah ada di split (train/val/test) tidak diambil lagi;
  - semua baris baru masuk `train`; baris val dan test tidak diubah sama sekali
    (dicek di skrip, berhenti jika berbeda);
  - foto yang hampir kembar (dHash, jarak Hamming <= 20) dengan foto val atau test
    mana pun dibuang, agar tidak ada kebocoran;
  - split.csv asli (results_gabungan) tidak ditimpa; keluaran di results_gabungan_plus.

Jalankan dari root repo:
    python data/tambah_scin_lemah.py --labels ..\\data_tambahan\\labels --raw ..\\data_tambahan
"""

from __future__ import annotations

import argparse
import ast
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_gabungan import HAMMING, OUT_DIR as BASE_DIR, ROOT, dhash, hamming, save_small  # noqa: E402
from unduh_dataset_tambahan import SCIN_BASE, SCIN_MAP, fetch  # noqa: E402

KELAS_TAMBAH = {"jamur (tinea)", "psoriasis", "dermatitis seboroik"}
LOW, HIGH = 0.3, 0.5
OUT_PLUS = ROOT / "ProjectML_Kulit" / "results_gabungan_plus"
OUT_IMG = ROOT / "ProjectML_Kulit" / "images_ext" / "scin_lemah"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    args = ap.parse_args()

    base = pd.read_csv(BASE_DIR / "split.csv")
    used_cases = set(base.loc[base["sumber"] == "scin", "kelompok"])  # "scin_<case_id>"
    lab = pd.read_csv(args.labels / "scin_labels.csv")
    cases = pd.read_csv(args.labels / "scin_cases.csv").set_index("case_id")

    rows = []
    for _, r in lab.iterrows():
        w = r["weighted_skin_condition_label"]
        if not isinstance(w, str) or not w.strip():
            continue
        w = ast.literal_eval(w)
        if not w:
            continue
        name, weight = max(w.items(), key=lambda kv: kv[1])
        kelas = SCIN_MAP.get(name)
        if kelas in KELAS_TAMBAH and LOW <= weight < HIGH and f"scin_{r['case_id']}" not in used_cases:
            c = cases.loc[r["case_id"]]
            for col in ("image_1_path", "image_2_path", "image_3_path"):
                if isinstance(c[col], str):
                    rows.append(dict(case_id=r["case_id"], kelas=kelas, bobot=weight, path=c[col],
                                     fst=c["fitzpatrick_skin_type"]))
    new = pd.DataFrame(rows)
    print("kandidat:", new.groupby("kelas")["case_id"].nunique().to_dict(), "kasus;", len(new), "foto")

    raw_dir = args.raw / "scin_lemah"
    for p in new["path"]:
        fetch(SCIN_BASE + p, raw_dir / Path(p).name)

    held = base[base["split"].isin(["val", "test"])]
    held_hash = np.stack([dhash(Image.open(ROOT / p)) for p in held["path"]])
    if OUT_IMG.exists():
        shutil.rmtree(OUT_IMG)
    kept, dropped, hashes = [], [], []
    for _, r in new.iterrows():
        src = raw_dir / Path(r["path"]).name
        dest = OUT_IMG / r["kelas"] / (Path(r["path"]).stem + ".jpg")
        if not src.is_file():
            dropped.append((r["case_id"], "tidak terunduh")); continue
        try:
            im = save_small(src, dest)
        except Exception as e:
            dropped.append((r["case_id"], f"rusak: {type(e).__name__}")); continue
        h = dhash(im)
        if (hamming(h, held_hash) <= HAMMING).any():
            dropped.append((r["case_id"], "kembar dengan foto val/test")); dest.unlink(); continue
        train_hash = np.stack([dhash(Image.open(ROOT / p)) for p in base.loc[base["split"] == "train", "path"]]) \
            if not hashes and False else None
        kept.append(dict(path=dest.relative_to(ROOT).as_posix(), kelas=r["kelas"],
                         label_asli=f"SCIN bobot {r['bobot']:.2f} (tambahan)", filename=dest.name,
                         y=None, ok=True, split="train", sumber="scin", kelompok=f"scin_{r['case_id']}",
                         fst=str(r["fst"])))
        hashes.append(h)
    classes = json.loads((BASE_DIR / "classes.json").read_text(encoding="utf-8"))
    add = pd.DataFrame(kept)
    add["y"] = add["kelas"].map(classes.index)
    print("ditambahkan ke train:", add.groupby("kelas")["kelompok"].nunique().to_dict(), "kasus;", len(add), "foto")
    print("dibuang:", pd.Series([d[1] for d in dropped]).value_counts().to_dict() if dropped else {})

    full = pd.concat([base, add[base.columns]], ignore_index=True)
    # pengaman: baris val dan test tidak boleh berubah
    a = base[base["split"].isin(["val", "test"])].reset_index(drop=True)
    b = full[full["split"].isin(["val", "test"])].reset_index(drop=True)
    assert a.equals(b), "val/test berubah!"
    OUT_PLUS.mkdir(parents=True, exist_ok=True)
    full.to_csv(OUT_PLUS / "split.csv", index=False)
    shutil.copy(BASE_DIR / "classes.json", OUT_PLUS / "classes.json")
    print(full.groupby(["sumber", "split", "kelas"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
