"""Evaluasi model klasifikasi penyakit kulit pada test set.

Yang dihitung:
  - akurasi dan macro-F1, dengan kisaran kepercayaan 95%
    (akurasi: Wilson; macro-F1: bootstrap 2000 kali)
  - sensitivitas dan spesifisitas per kelas (satu lawan sisanya) + Wilson 95%
  - pembanding tebak kelas mayoritas
  - confusion matrix, pasangan kelas yang paling sering tertukar,
    dan daftar foto yang salah ditebak
  - uji kecerahan tiga kondisi: foto asli, foto digelapkan, foto digelapkan
    lalu dinaikkan kecerahannya dengan quality.enhance (Mode A)
  - perbandingan berpasangan antar model (uji McNemar eksak)

Contoh (dari root repo):
    python eval/evaluate.py
    python eval/evaluate.py --models resnet50 efficientnet_b0 ensemble
    python eval/evaluate.py --weights-dir models --tag v2

Semua tabel dan gambar disimpan di results/ (atau results/<tag>/).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quality import quality as q  # noqa: E402

DATA_DIR = ROOT / "ProjectML_Kulit" / "results_sd198_cleaned"
DEFAULT_SPLIT = DATA_DIR / "split.csv"
DEFAULT_CLASSES = DATA_DIR / "classes.json"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DARKEN_FACTORS = (0.6, 0.4, 0.25)
# ambang keyakinan yang dipakai demo (demo_app.CONFIDENCE_THRESHOLD), ditetapkan sebelum evaluasi
CONFIDENCE_THRESHOLD = 0.70
SEED = 42


# ---------------------------------------------------------------- statistik
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Kisaran kepercayaan Wilson untuk proporsi k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_macro_f1(y, p, n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        scores.append(f1_score(y[idx], p[idx], average="macro", zero_division=0))
    return tuple(np.percentile(scores, [2.5, 97.5]))


def mcnemar_exact(correct_a, correct_b):
    """Uji McNemar eksak: apakah dua model berbeda pada foto yang sama?"""
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(binomtest(b, b + c, 0.5).pvalue)


# ---------------------------------------------------------------- model
def eval_transform(size: int):
    return transforms.Compose(
        [transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )


def model_spec(name: str, default_size: int) -> tuple[str, int]:
    """Arsitektur timm dan ukuran gambar untuk nama model.

    Jika results/training/<nama>_config.json ada (hasil train/train.py), ambil
    arch dan img_size dari sana; jika tidak, nama dianggap nama arsitektur.
    """
    cfg = ROOT / "results" / "training" / f"{name}_config.json"
    if cfg.is_file():
        meta = json.loads(cfg.read_text(encoding="utf-8"))
        return meta["arch"], int(meta.get("img_size", default_size))
    return name, default_size


def load_model(arch: str, weights: Path, n_classes: int, device):
    model = timm.create_model(arch, pretrained=False, num_classes=n_classes)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state and "arch" in state:
        state = state["model"]
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def predict_probs(model, images, size, device, tta=False, batch_size=16):
    tf = eval_transform(size)
    out = []
    for start in range(0, len(images), batch_size):
        x = torch.stack([tf(im) for im in images[start : start + batch_size]]).to(device)
        views = [x]
        if tta:
            views += [torch.flip(x, dims=(-1,)), torch.flip(x, dims=(-2,)), torch.flip(x, dims=(-1, -2))]
        probs = torch.stack(
            [torch.softmax(model(v).float(), dim=1) for v in views]
        ).mean(0)
        out.append(probs.cpu())
    return torch.cat(out).numpy()


# ---------------------------------------------------------------- metrik
def metrics_table(y, p, classes):
    cm = confusion_matrix(y, p, labels=range(len(classes)))
    rows = []
    for i, c in enumerate(classes):
        tp = int(cm[i, i]); fn = int(cm[i].sum() - tp)
        fp = int(cm[:, i].sum() - tp); tn = int(cm.sum() - tp - fn - fp)
        s_lo, s_hi = wilson(tp, tp + fn)
        sp_lo, sp_hi = wilson(tn, tn + fp)
        rows.append({
            "kelas": c, "n": tp + fn,
            "sensitivitas": tp / max(tp + fn, 1), "sens_ci_low": s_lo, "sens_ci_high": s_hi,
            "spesifisitas": tn / max(tn + fp, 1), "spes_ci_low": sp_lo, "spes_ci_high": sp_hi,
            "presisi": tp / max(tp + fp, 1),
            "f1": f1_score(y == i, p == i, zero_division=0),
        })
    return pd.DataFrame(rows), cm


def summary_row(name, y, p):
    k, n = int((y == p).sum()), len(y)
    lo, hi = wilson(k, n)
    f_lo, f_hi = bootstrap_macro_f1(y, p)
    return {
        "model": name, "n": n, "akurasi": k / n, "akurasi_ci_low": lo, "akurasi_ci_high": hi,
        "macro_f1": f1_score(y, p, average="macro", zero_division=0),
        "macro_f1_ci_low": f_lo, "macro_f1_ci_high": f_hi,
    }


def confidence_table(y, probs, threshold=CONFIDENCE_THRESHOLD):
    """Akurasi pada foto yang yakin (>= ambang) vs tidak yakin, plus akurasi top-2."""
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    top2 = (np.argsort(-probs, axis=1)[:, :2] == y[:, None]).any(1)
    rows = []
    for group, mask in (("yakin (>= ambang)", conf >= threshold), ("tidak yakin (< ambang)", conf < threshold),
                        ("semua", np.ones_like(correct))):
        k, n = int(correct[mask].sum()), int(mask.sum())
        lo, hi = wilson(k, n)
        rows.append({"kelompok": group, "ambang": threshold, "n": n, "benar": k,
                     "akurasi": k / n if n else float("nan"), "ci_low": lo, "ci_high": hi,
                     "akurasi_top2": float(top2[mask].mean()) if n else float("nan")})
    return pd.DataFrame(rows)


def plot_confusion(cm, classes, title, path):
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n({norm[i, j]:.0%})", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Label sebenarnya"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def confused_pairs(cm, classes):
    rows = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j]:
                rows.append({"label_sebenarnya": classes[i], "ditebak_sebagai": classes[j],
                             "jumlah": int(cm[i, j]), "persen_dari_kelas": cm[i, j] / cm[i].sum()})
    return pd.DataFrame(rows).sort_values("jumlah", ascending=False)


def error_grid(test_df, probs, classes, path, n=12):
    """Contoh foto yang salah ditebak (paling yakin salah). Disimpan lokal saja."""
    pred = probs.argmax(1)
    wrong = np.where(pred != test_df["y"].to_numpy())[0]
    wrong = wrong[np.argsort(-probs[wrong].max(1))][:n]
    if len(wrong) == 0:
        return
    cols = 4; rows = math.ceil(len(wrong) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.3))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).ravel(), wrong):
        row = test_df.iloc[i]
        ax.imshow(Image.open(ROOT / row["path"]).convert("RGB").resize((224, 224)))
        ax.set_title(f"asli: {row['kelas']}\ntebak: {classes[pred[i]]} ({probs[i].max():.0%})", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# ---------------------------------------------------------------- kecerahan
def darken(img: Image.Image, factor: float) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32) * factor
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- main
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    ap.add_argument("--classes", type=Path, default=DEFAULT_CLASSES)
    ap.add_argument("--weights-dir", type=Path, default=DATA_DIR,
                    help="folder berisi <arsitektur>_best.pt")
    ap.add_argument("--models", nargs="+", default=["resnet50", "efficientnet_b0", "ensemble"])
    ap.add_argument("--ensemble", nargs="+", default=None,
                    help="anggota ensemble (default: semua model di --models)")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--tta", action="store_true", help="rata-rata dengan flip horizontal/vertikal")
    ap.add_argument("--subset", default="test", choices=["test", "val"],
                    help="bagian data yang dievaluasi (val untuk memilih model)")
    ap.add_argument("--tag", default="", help="subfolder hasil, misalnya v2")
    ap.add_argument("--no-brightness", action="store_true", help="lewati uji kecerahan")
    return ap.parse_args()


def main():
    args = parse_args()
    out = ROOT / "results" / args.tag if args.tag else ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    local = out / "local_only"  # gambar turunan dataset, tidak di-commit
    local.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)

    classes = json.loads(args.classes.read_text(encoding="utf-8"))
    frame = pd.read_csv(args.split)
    train_df = frame[frame["split"] == "train"]
    test_df = frame[frame["split"] == args.subset].reset_index(drop=True)
    y = test_df["y"].to_numpy()
    print(f"Perangkat: {device} | {args.subset}: {len(test_df)} foto | kelas: {classes}")

    images = [Image.open(ROOT / p).convert("RGB") for p in test_df["path"]]

    # anggota ensemble = semua model yang disebut di --models (atau --ensemble jika diberikan)
    archs = [m for m in args.models if m != "ensemble"]
    members = args.ensemble or archs or ["resnet50", "efficientnet_b0"]
    archs = list(dict.fromkeys(archs + (members if "ensemble" in args.models else [])))
    specs = {a: model_spec(a, args.img_size) for a in archs}
    models = {a: load_model(specs[a][0], args.weights_dir / f"{a}_best.pt", len(classes), device) for a in archs}

    def run(imgs):
        probs = {a: predict_probs(m, imgs, specs[a][1], device, tta=args.tta) for a, m in models.items()}
        if "ensemble" in args.models:
            probs["ensemble"] = np.mean([probs[a] for a in members], axis=0)
        return {k: v for k, v in probs.items() if k in args.models}

    probs = run(images)

    # -------- ringkasan
    majority = int(train_df["y"].value_counts().idxmax())
    rows = [summary_row(f"baseline mayoritas ({classes[majority]})", y, np.full_like(y, majority))]
    preds = {}
    for name, pr in probs.items():
        p = pr.argmax(1); preds[name] = p
        rows.append(summary_row(name, y, p))
        table, cm = metrics_table(y, p, classes)
        table.to_csv(out / f"{name}_per_kelas.csv", index=False)
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(out / f"{name}_confusion.csv")
        plot_confusion(cm, classes, f"{name} ({args.subset}, n={len(y)})", out / f"{name}_confusion.png")
        confused_pairs(cm, classes).to_csv(out / f"{name}_pasangan_tertukar.csv", index=False)
        wrong = test_df.assign(prediksi=[classes[i] for i in p], yakin=pr.max(1))
        wrong[wrong["prediksi"] != wrong["kelas"]][["filename", "label_asli", "kelas", "prediksi", "yakin"]] \
            .sort_values("yakin", ascending=False).to_csv(out / f"{name}_salah_tebak.csv", index=False)
        error_grid(test_df, pr, classes, local / f"{name}_contoh_salah.png")
        pd.DataFrame(pr, columns=classes).assign(filename=test_df["filename"], y=y) \
            .to_csv(out / f"{name}_probabilitas_test.csv", index=False)
        confidence_table(y, pr).to_csv(out / f"{name}_analisis_keyakinan.csv", index=False)
        print(f"\n=== {name} ===")
        print(table.round(3).to_string(index=False))

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "ringkasan_evaluasi.csv", index=False)
    print(f"\n=== Ringkasan ({args.subset}) ===")
    print(summary.round(3).to_string(index=False))

    # -------- perbandingan berpasangan
    names = list(preds)
    comp = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            nb, nc, pval = mcnemar_exact(preds[a] == y, preds[b] == y)
            comp.append({"model_a": a, "model_b": b, "hanya_a_benar": nb, "hanya_b_benar": nc, "p_mcnemar": pval})
    if comp:
        pd.DataFrame(comp).to_csv(out / "perbandingan_mcnemar.csv", index=False)
        print("\n=== McNemar ===\n" + pd.DataFrame(comp).round(4).to_string(index=False))

    # -------- uji kecerahan tiga kondisi
    if not args.no_brightness:
        rows = []
        for name, p in preds.items():
            rows.append({"model": name, "kondisi": "asli", "faktor_gelap": 1.0,
                         "kecerahan_rata2": np.mean([q.measure(im)[0] for im in images]),
                         "akurasi": (p == y).mean(),
                         "macro_f1": f1_score(y, p, average="macro", zero_division=0)})
        for factor in DARKEN_FACTORS:
            dark = [darken(im, factor) for im in images]
            fixed = [q.enhance(im) for im in dark]
            for cond, imgs in (("digelapkan", dark), ("digelapkan + enhance", fixed)):
                bright = np.mean([q.measure(im)[0] for im in imgs])
                for name, pr in run(imgs).items():
                    p = pr.argmax(1)
                    rows.append({"model": name, "kondisi": cond, "faktor_gelap": factor,
                                 "kecerahan_rata2": bright, "akurasi": (p == y).mean(),
                                 "macro_f1": f1_score(y, p, average="macro", zero_division=0)})
        bright_df = pd.DataFrame(rows)
        bright_df.to_csv(out / "uji_kecerahan.csv", index=False)
        print("\n=== Uji kecerahan ===\n" + bright_df.round(3).to_string(index=False))

        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for name in preds:
            part = bright_df[bright_df["model"] == name]
            base = part[part["kondisi"] == "asli"]["akurasi"].iloc[0]
            for cond, style in (("digelapkan", "--"), ("digelapkan + enhance", "-")):
                sub = part[part["kondisi"] == cond].sort_values("faktor_gelap", ascending=False)
                ax.plot([1.0] + sub["faktor_gelap"].tolist(), [base] + sub["akurasi"].tolist(),
                        style, marker="o", label=f"{name} - {cond}")
        ax.invert_xaxis()
        ax.set_xlabel("Faktor kecerahan (1 = foto asli)"); ax.set_ylabel("Akurasi test")
        ax.set_title("Pengaruh foto gelap dan Mode A (enhance)")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(out / "uji_kecerahan.png", dpi=150); plt.close(fig)

    def rel(path: Path) -> str:  # simpan path relatif supaya tidak memuat folder pribadi
        path = path.resolve()
        return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name

    meta = {"split": rel(args.split),
            "weights_dir": rel(args.weights_dir), "models": args.models, "ensemble": members, "tta": args.tta,
            "img_size": args.img_size, "device": str(device), "subset": args.subset, "n": int(len(y))}
    (out / "evaluasi_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nHasil tersimpan di {out}")


if __name__ == "__main__":
    main()
