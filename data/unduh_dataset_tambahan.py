"""Unduh foto SCIN dan Fitzpatrick17k untuk 4 kelas (dermatitis seboroik, eksim, tinea, psoriasis).

Sumber resmi:
  - SCIN (Google Research & Stanford, Ward et al., JAMA Netw Open 2024), lisensi SCIN Data Use License.
    Bucket publik gs://dx-scin-public-data. Dipilih kasus yang diagnosis teratas dermatolognya salah
    satu dari 4 kelas dengan bobot >= 0,5.
  - Fitzpatrick17k (Groh et al., CVPR Workshop 2021), lisensi CC BY-NC-SA 3.0. Foto diunduh dari link
    aslinya; sebagian besar link DermaAmin sudah mati (404), jadi hanya sebagian yang terunduh.
    Tidak ada kelas tinea di Fitzpatrick17k.

Jalankan dari root repo (butuh sekitar 1,3 GB ruang kosong):
    python data/unduh_dataset_tambahan.py --out ../data_tambahan
Keluaran: <out>/labels/{scin_pilihan.csv, fitz_pilihan.csv}, <out>/scin/*.png, <out>/fitz/*.jpg,
<out>/log_unduh.csv. Lanjutkan dengan data/prepare_gabungan.py --labels <out>/labels --raw <out>.
Foto hasil unduhan TIDAK boleh di-commit.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

SCIN_BASE = "https://storage.googleapis.com/dx-scin-public-data/"
FITZ_CSV = "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv"
SCIN_MAP = {"Eczema": "eksim", "Psoriasis": "psoriasis", "Tinea": "jamur (tinea)",
            "Seborrheic Dermatitis": "dermatitis seboroik"}
FITZ_MAP = {"seborrheic dermatitis": "dermatitis seboroik", "eczema": "eksim",
            "dyshidrotic eczema": "eksim", "psoriasis": "psoriasis"}
MIN_WEIGHT = 0.5
UA = {"User-Agent": "Mozilla/5.0 (research dataset download)"}


def fetch(url: str, dest: Path, tries: int = 4, pause: float = 0.0) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        return "ada"
    for i in range(tries):
        try:
            time.sleep(pause)
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                data = r.read()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                return f"http{e.code}"
            time.sleep(3 * (i + 1))
        except Exception:
            time.sleep(3 * (i + 1))
    return "gagal"


def scin_selection(labels: Path) -> pd.DataFrame:
    lab = pd.read_csv(labels / "scin_labels.csv")
    cases = pd.read_csv(labels / "scin_cases.csv")
    rows = []
    for _, r in lab.iterrows():
        w = r["weighted_skin_condition_label"]
        if not isinstance(w, str) or not w.strip():
            continue
        w = ast.literal_eval(w)
        if not w:
            continue
        name, weight = max(w.items(), key=lambda kv: kv[1])
        if name in SCIN_MAP and weight >= MIN_WEIGHT:
            rows.append((r["case_id"], SCIN_MAP[name], weight))
    sel = pd.DataFrame(rows, columns=["case_id", "kelas", "bobot"]).merge(
        cases[["case_id", "image_1_path", "image_2_path", "image_3_path", "fitzpatrick_skin_type"]], on="case_id")
    images = []
    for _, r in sel.iterrows():
        for col in ("image_1_path", "image_2_path", "image_3_path"):
            if isinstance(r[col], str):
                images.append({"case_id": r["case_id"], "kelas": r["kelas"], "bobot": r["bobot"],
                               "fst": r["fitzpatrick_skin_type"], "path": r[col]})
    return pd.DataFrame(images)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    labels = args.out / "labels"
    labels.mkdir(parents=True, exist_ok=True)

    for name in ("scin_labels.csv", "scin_cases.csv"):
        print(name, fetch(SCIN_BASE + "dataset/" + name, labels / name))
    print("fitzpatrick17k.csv", fetch(FITZ_CSV, labels / "fitzpatrick17k.csv"))

    scin = scin_selection(labels)
    scin.to_csv(labels / "scin_pilihan.csv", index=False)
    fitz = pd.read_csv(labels / "fitzpatrick17k.csv")
    fitz = fitz[fitz["label"].isin(FITZ_MAP)].copy()
    fitz["kelas"] = fitz["label"].map(FITZ_MAP)
    fitz.to_csv(labels / "fitz_pilihan.csv", index=False)
    print(f"dipilih: SCIN {len(scin)} foto, Fitzpatrick17k {len(fitz)} foto")

    log = []
    jobs = [(SCIN_BASE + p, args.out / "scin" / Path(p).name) for p in scin["path"]]
    with cf.ThreadPoolExecutor(8) as ex:
        for (url, dest), st in zip(jobs, ex.map(lambda j: fetch(*j), jobs)):
            log.append(("scin", url, dest.name, st))
    fitz = fitz.dropna(subset=["url"])
    jobs = [(u, args.out / "fitz" / f"{h}.jpg") for u, h in zip(fitz["url"], fitz["md5hash"])]
    with cf.ThreadPoolExecutor(3) as ex:
        for (url, dest), st in zip(jobs, ex.map(lambda j: fetch(j[0], j[1], pause=0.5), jobs)):
            log.append(("fitz", url, dest.name, st))
    frame = pd.DataFrame(log, columns=["sumber", "url", "file", "status"])
    frame.to_csv(args.out / "log_unduh.csv", index=False)
    print(frame.groupby(["sumber", "status"]).size().to_string())


if __name__ == "__main__":
    main()
