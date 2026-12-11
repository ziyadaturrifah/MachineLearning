"""Bangun bank fitur penjaga foto dan uji kemampuannya menolak foto asing.

Jalankan dari root repo setelah dataset gabungan disiapkan
(docs/panduan-training-gabungan.md):
    python ood/build_bank.py --split ProjectML_Kulit/results_gabungan/split.csv --non-skin <folder foto bukan kulit>

Tanpa --split, bank dibangun dari 533 foto latih SD-198 saja (versi lama). Versi itu
menolak 11% foto ponsel SCIN asli sebagai bukan kulit, jadi untuk aplikasi pakai
split gabungan (1.363 foto latih: SD-198, SCIN, Fitzpatrick17k).

Keluaran:
    models/feature_bank_convnext_tiny_s2.npz   (bank fitur + k + ambang; unggah ke Releases)
    results/ood/ringkasan_penjaga.csv          (persentase foto yang lolos per kelompok)
    results/ood/skor_per_foto.csv              (skor tiap foto uji)

Kelompok uji:
    val, test              : foto lesi empat kelas (seharusnya lolos)
    test <sumber>          : foto uji per sumber, bila split punya kolom "sumber"
    penyakit kulit lain    : contoh dari 182 kelas SD-198 di luar 16 subtipe yang dipakai (seharusnya ditolak)
    bukan kulit            : foto barang/pemandangan dari --non-skin (seharusnya ditolak)

Set "bukan kulit" ikut dipakai menentukan ambang tolak, jadi angka penolakannya
optimistis; uji ulang dengan foto baru yang tidak dipakai di sini.
"""

from __future__ import annotations

import argparse
import io
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ood.gate import BANK_FILE, embed, knn_score  # noqa: E402

SPLIT = ROOT / "ProjectML_Kulit" / "results_sd198_cleaned" / "split.csv"
CLASSES = ROOT / "ProjectML_Kulit" / "results_sd198_cleaned" / "classes.json"
WEIGHTS = ROOT / "models" / "convnext_tiny_s2_best.pt"
K = 5
ACCEPT_RATE = 0.95
REJECT_QUANTILE = 0.01
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def featurize(model, images, device, batch_size=32):
    out = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack([TRANSFORM(im) for im in images[i:i + batch_size]]).to(device)
        out.append(embed(model, batch))
    return np.concatenate(out)


@torch.inference_mode()
def max_softmax(model, images, device, batch_size=32):
    out = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack([TRANSFORM(im) for im in images[i:i + batch_size]]).to(device)
        out.append(torch.softmax(model(batch).float(), 1).max(1).values.cpu().numpy())
    return np.concatenate(out)


def auroc(inside, outside):
    """Peluang skor foto asing > skor foto lesi (1 = sempurna, 0,5 = acak)."""
    a, b = np.asarray(inside), np.asarray(outside)
    greater = (b[:, None] > a[None, :]).mean()
    ties = (b[:, None] == a[None, :]).mean()
    return float(greater + 0.5 * ties)


def other_skin_diseases(archive, used_labels, n, seed=0):
    with zipfile.ZipFile(archive) as z:
        names = [x for x in z.namelist() if x.lower().endswith((".jpg", ".jpeg", ".png"))
                 and x.split("/")[-2] not in used_labels]
        random.Random(seed).shuffle(names)
        return [(x, Image.open(io.BytesIO(z.read(x))).convert("RGB")) for x in names[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path, default=SPLIT,
                    help="split.csv yang foto latihnya dijadikan bank (default: SD-198 saja)")
    ap.add_argument("--archive", type=Path, default=ROOT / "SD-198.zip")
    ap.add_argument("--n-other", type=int, default=600)
    ap.add_argument("--non-skin", type=Path, help="folder foto bukan kulit untuk pengujian")
    ap.add_argument("--out-bank", type=Path, default=BANK_FILE)
    ap.add_argument("--out-results", type=Path, default=ROOT / "results" / "ood")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = pd.read_json(CLASSES, typ="series").tolist()
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=len(classes))
    model.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True))
    model = model.to(device).eval()

    split = pd.read_csv(args.split)
    load = lambda paths: [Image.open(ROOT / p).convert("RGB") for p in paths]
    groups = {}
    train = split[split["split"] == "train"]
    bank = featurize(model, load(train["path"]), device)
    for subset in ("val", "test"):
        part = split[split["split"] == subset]
        groups[subset] = (part["filename"].tolist(), load(part["path"]))
    if "sumber" in split.columns and split["sumber"].nunique() > 1:
        for source, part in split[split["split"] == "test"].groupby("sumber", sort=False):
            groups[f"test {source}"] = (part["filename"].tolist(), load(part["path"]))
    others = other_skin_diseases(args.archive, set(split["label_asli"]), args.n_other)
    groups["penyakit kulit lain"] = ([x for x, _ in others], [im for _, im in others])
    if args.non_skin:
        files = sorted(p for p in args.non_skin.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        groups["bukan kulit"] = ([p.name for p in files], [Image.open(p).convert("RGB") for p in files])

    scores, msp = {}, {}
    for name, (_, images) in groups.items():
        scores[name] = knn_score(featurize(model, images, device), bank, K)
        msp[name] = max_softmax(model, images, device)
    threshold = float(np.quantile(scores["val"], ACCEPT_RATE))
    if "bukan kulit" in scores:
        reject = float(np.quantile(scores["bukan kulit"], REJECT_QUANTILE))
    else:
        reject = float(scores["val"].max())
    reject = max(reject, threshold)

    rows, per_photo = [], []
    for name, (files, _) in groups.items():
        s = scores[name]
        row = {"kelompok": name, "n": len(s),
               "tanpa_peringatan": float((s <= threshold).mean()),
               "dengan_peringatan": float(((s > threshold) & (s <= reject)).mean()),
               "ditolak": float((s > reject).mean())}
        if name not in ("val", "test") and not name.startswith("test "):
            row["auroc_knn"] = auroc(scores["test"], s)
            row["auroc_keyakinan_softmax"] = auroc(-msp["test"], -msp[name])
        rows.append(row)
        per_photo += [{"kelompok": name, "file": f, "skor": float(v), "status": "lolos" if v <= threshold else ("peringatan" if v <= reject else "ditolak"),
                       "keyakinan_maks": float(m)} for f, v, m in zip(files, s, msp[name])]

    args.out_bank.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_bank, features=bank.astype(np.float16), k=K, threshold=threshold,
                        threshold_reject=reject)
    args.out_results.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out_results / "ringkasan_penjaga.csv", index=False)
    pd.DataFrame(per_photo).to_csv(args.out_results / "skor_per_foto.csv", index=False)
    print(f"k={K}, ambang peringatan={threshold:.4f} (persentil {ACCEPT_RATE:.0%} validasi), "
          f"ambang tolak={reject:.4f} (persentil {REJECT_QUANTILE:.0%} foto bukan kulit)")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
