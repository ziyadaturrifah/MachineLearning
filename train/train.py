"""Training ulang dengan perbaikan supaya model benar-benar belajar.

Masalah pada training sebelumnya (lihat history.csv di results_sd198_cleaned/):
  1. EfficientNet-B0: loss awal 3,56, padahal untuk 4 kelas loss acak seharusnya
     sekitar ln(4) = 1,39. Penyebabnya inisialisasi lapisan klasifikasi bawaan
     timm (skala 1/sqrt(jumlah_kelas)) yang terlalu besar untuk 4 kelas, sehingga
     logit awal sangat besar dan banyak epoch terbuang untuk "memperbaikinya".
     Perbaikan: lapisan klasifikasi diinisialisasi kecil (std 0,01).
  2. ResNet50: loss training hanya turun dari 1,27 ke 1,14 selama 20 epoch dan
     akurasi validasi datar di ~49% -> model underfitting karena learning rate
     backbone terlalu kecil (1e-5 sampai 5e-5).
     Perbaikan: learning rate backbone 1e-4 s.d. 2e-4, jadwal cosine + warmup.

Lainnya: label smoothing 0,1, augmentasi sedikit lebih kuat, foto dimuat sekali
ke memori (lebih cepat), checkpoint dipilih dari macro-F1 VALIDASI (test tidak
disentuh selama training).

Contoh (dari root repo):
    python train/train.py --arch resnet50
    python train/train.py --arch efficientnet_b0 --epochs 40
    python train/train.py --arch convnext_tiny.fb_in22k --backbone-lr 1e-4

Hasil: models/<nama>_best.pt dan results/training/<nama>_history.csv
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "ProjectML_Kulit" / "results_sd198_cleaned"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CACHE_SIDE = 320  # sisi pendek foto saat disimpan di memori


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_image(path: Path, side: int) -> Image.Image:
    with Image.open(path) as im:
        im = im.convert("RGB")
        scale = side / min(im.size)
        if scale < 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.BICUBIC)
        return im.copy()


class SkinDS(Dataset):
    def __init__(self, images, labels, tf):
        self.images, self.labels, self.tf = images, labels, tf

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.tf(self.images[i]), self.labels[i]


def build_model(arch: str, n_classes: int, drop_rate: float) -> nn.Module:
    model = timm.create_model(arch, pretrained=True, num_classes=n_classes, drop_rate=drop_rate)
    head = model.get_classifier()
    if isinstance(head, nn.Linear):
        nn.init.normal_(head.weight, std=0.01)
        nn.init.zeros_(head.bias)
    return model


@torch.no_grad()
def predict(model, loader, device):
    model.eval(); ys, ps = [], []
    for x, y in loader:
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        ps.append(logits.float().softmax(1).cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--name", default=None, help="nama file keluaran (default = arch)")
    ap.add_argument("--split", type=Path, default=DATA_DIR / "split.csv")
    ap.add_argument("--classes", type=Path, default=DATA_DIR / "classes.json")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--head-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--backbone-lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--drop-rate", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trainval", action="store_true",
                    help="latih dengan train+val (tanpa pemilihan checkpoint; untuk model final demo)")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="lanjutkan dari bobot model yang sudah dilatih (misalnya model final lama)")
    ap.add_argument("--sd198-weight", type=float, default=1.0,
                    help="porsi sampling foto SD-198 dibanding sumber lain (butuh kolom sumber di split)")
    ap.add_argument("--select-sources", nargs="+", default=None,
                    help="pilih checkpoint dari rata-rata macro-F1 validasi per sumber ini (misalnya sd198 scin)")
    ap.add_argument("--class-boost", nargs="+", default=None, metavar="KELAS=FAKTOR",
                    help="kalikan bobot loss kelas tertentu, mis. 'jamur (tinea)=1.5' 'psoriasis=1.5'")
    ap.add_argument("--out-models", type=Path, default=ROOT / "models")
    ap.add_argument("--out-results", type=Path, default=ROOT / "results" / "training")
    args = ap.parse_args()

    backbone_lr = args.backbone_lr or {"resnet50": 2e-4}.get(args.arch.split(".")[0], 1e-4)
    name = args.name or args.arch.split(".")[0]
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_models.mkdir(parents=True, exist_ok=True)
    args.out_results.mkdir(parents=True, exist_ok=True)

    classes = json.loads(args.classes.read_text(encoding="utf-8"))
    frame = pd.read_csv(args.split)
    train_df = frame[frame["split"].isin(["train", "val"] if args.trainval else ["train"])]
    val_df = frame[frame["split"] == "val"]
    print(f"{name}: device={device} train={len(train_df)} val={len(val_df)} backbone_lr={backbone_lr}")

    t0 = time.time()
    tr_imgs = [load_image(ROOT / p, CACHE_SIDE) for p in train_df["path"]]
    va_imgs = [load_image(ROOT / p, CACHE_SIDE) for p in val_df["path"]]
    print(f"foto dimuat dalam {time.time() - t0:.0f} detik")

    s = args.img_size
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(s, scale=(0.5, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.4, contrast=0.3, saturation=0.1, hue=0.02),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
    ])
    eval_tf = transforms.Compose([transforms.Resize((s, s)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    workers = 0 if os.name == "nt" else 2
    g = torch.Generator().manual_seed(args.seed)
    sample_w = np.ones(len(train_df))
    if args.sd198_weight != 1.0:
        sample_w = np.where(train_df["sumber"].to_numpy() == "sd198", args.sd198_weight, 1.0)
        sampler = WeightedRandomSampler(sample_w, num_samples=len(train_df), replacement=True, generator=g)
        loader_kw = {"sampler": sampler}
    else:
        loader_kw = {"shuffle": True, "generator": g}
    train_dl = DataLoader(SkinDS(tr_imgs, train_df["y"].tolist(), train_tf), batch_size=args.batch_size,
                          drop_last=True, num_workers=workers, pin_memory=True, **loader_kw)
    val_dl = DataLoader(SkinDS(va_imgs, val_df["y"].tolist(), eval_tf), batch_size=32,
                        num_workers=workers, pin_memory=True)

    counts = np.bincount(train_df["y"], weights=sample_w, minlength=len(classes))
    class_w = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32, device=device)
    for item in args.class_boost or []:
        kelas, faktor = item.rsplit("=", 1)
        class_w[classes.index(kelas)] *= float(faktor)
    crit = nn.CrossEntropyLoss(weight=class_w, label_smoothing=args.label_smoothing)

    model = build_model(args.arch, len(classes), args.drop_rate)
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location="cpu", weights_only=True))
    model = model.to(device)
    val_src = val_df["sumber"].to_numpy() if "sumber" in val_df else None
    head_params = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": backbone_lr},
        {"params": head_params, "lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    base_lrs = [backbone_lr, args.head_lr]

    steps_per_epoch = len(train_dl)
    total = args.epochs * steps_per_epoch
    warm = args.head_epochs * steps_per_epoch

    def set_lr(step):
        for idx, (grp, base) in enumerate(zip(opt.param_groups, base_lrs)):
            if step < warm:  # tahap 1: backbone beku (lr 0), hanya kepala dilatih
                grp["lr"] = 0.0 if idx == 0 else base
            else:
                t = (step - warm) / max(1, total - warm)
                grp["lr"] = base * (0.5 * (1 + math.cos(math.pi * t)))

    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ckpt = args.out_models / f"{name}_best.pt"
    best, hist, step = -1.0, [], 0
    for epoch in range(1, args.epochs + 1):
        model.train(); total_loss, seen = 0.0, 0
        for x, y in train_dl:
            set_lr(step); step += 1
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            total_loss += loss.item() * len(x); seen += len(x)
        yv, pv = predict(model, val_dl, device)
        acc = float((pv.argmax(1) == yv).mean())
        f1 = float(f1_score(yv, pv.argmax(1), average="macro"))
        row = {"epoch": epoch, "train_loss": total_loss / seen, "val_acc": acc, "val_macro_f1": f1}
        if args.select_sources:
            per = [float(f1_score(yv[val_src == src], pv.argmax(1)[val_src == src], average="macro"))
                   for src in args.select_sources]
            row.update({f"val_f1_{src}": v for src, v in zip(args.select_sources, per)})
            f1 = row["val_skor_pilih"] = float(np.mean(per))
        hist.append(row)
        flag = ""
        if args.trainval or f1 > best:
            best = f1 if not args.trainval else best
            torch.save(model.state_dict(), ckpt); flag = "  <- disimpan"
        print(f"epoch {epoch:2d}/{args.epochs} loss {total_loss / seen:.3f} "
              f"val acc {acc:.3f} macroF1 {f1:.3f}{flag}", flush=True)

    pd.DataFrame(hist).to_csv(args.out_results / f"{name}_history.csv", index=False)
    def rel(path: Path) -> str:  # path relatif supaya tidak memuat folder pribadi
        path = path.resolve()
        return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name

    meta = {k: (rel(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    meta.update(backbone_lr=backbone_lr, best_val_macro_f1=best, classes=classes,
                minutes=round((time.time() - t0) / 60, 1))
    (args.out_results / f"{name}_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"selesai. val macro-F1 terbaik {best:.3f}. model: {ckpt}")


if __name__ == "__main__":
    main()
