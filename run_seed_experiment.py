import argparse
import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "ProjectML_Kulit" / "results_sd198_cleaned"
OUTPUT = RESULTS / "seed_experiment"
MANIFEST = RESULTS / "sd198_4classes_clean.csv"
SEEDS = (42, 123, 2025)
CLASSES = ("dermatitis seboroik", "eksim", "jamur (tinea)", "psoriasis")
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 2 if os.name == "nt" else 4
HEAD_EPOCHS = 3
MODEL_CONFIG = {
    "efficientnet_b0": {
        "finetune_epochs": 37,
        "head_lr": 1e-3,
        "classifier_lr": 1e-4,
        "backbone_lr": 1e-5,
    },
    "resnet50": {
        "finetune_epochs": 20,
        "head_lr": 1e-3,
        "classifier_lr": 1e-4,
        "backbone_lr": 5e-5,
    },
}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

TRAIN_TRANSFORM = transforms.Compose(
    [
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.4, contrast=0.3, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)
EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)


class SkinDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform: transforms.Compose):
        self.paths = frame["path"].tolist()
        self.labels = frame["y"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = Image.open(self.paths[index]).convert("RGB")
        return self.transform(image), self.labels[index]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def predict(model, loader, device):
    model.eval()
    targets, predictions = [], []
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                logits = model(images)
            targets.extend(labels.numpy().tolist())
            predictions.extend(logits.float().argmax(1).cpu().tolist())
    return np.asarray(targets), np.asarray(predictions)


def train_model(name, seed, train_df, val_df, class_weights, device):
    config = MODEL_CONFIG[name]
    seed_everything(seed)
    model = timm.create_model(name, pretrained=True, num_classes=len(CLASSES)).to(device)
    classifier = list(model.get_classifier().parameters())
    classifier_ids = {id(parameter) for parameter in classifier}
    backbone = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in classifier_ids
    ]
    train_loader = DataLoader(
        SkinDataset(train_df, TRAIN_TRANSFORM),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        SkinDataset(val_df, EVAL_TRANSFORM),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    best_f1 = -1.0
    checkpoint = OUTPUT / "checkpoints" / f"{name}_seed_{seed}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in classifier:
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(
        classifier, lr=config["head_lr"], weight_decay=1e-4
    )
    stages = [
        ("head", HEAD_EPOCHS, optimizer),
        (
            "finetune",
            config["finetune_epochs"],
            torch.optim.AdamW(
                [
                    {"params": backbone, "lr": config["backbone_lr"]},
                    {"params": classifier, "lr": config["classifier_lr"]},
                ],
                weight_decay=1e-4,
            ),
        ),
    ]

    for stage, epochs, optimizer in stages:
        if stage == "finetune":
            for parameter in model.parameters():
                parameter.requires_grad = True
        for epoch in range(epochs):
            model.train()
            running_loss = 0.0
            for images, labels in train_loader:
                images = images.to(device)
                labels = labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type="cuda", enabled=device.type == "cuda"
                ):
                    loss = criterion(model(images), labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running_loss += loss.item() * len(images)

            y_val, pred_val = predict(model, val_loader, device)
            val_f1 = f1_score(y_val, pred_val, average="macro", zero_division=0)
            train_loss = running_loss / len(train_df)
            history.append(
                {
                    "seed": seed,
                    "model": name,
                    "stage": stage,
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "val_acc": float((y_val == pred_val).mean()),
                    "val_macro_f1": val_f1,
                }
            )
            print(
                f"[{name} seed={seed}] {stage} {epoch + 1}/{epochs} "
                f"loss={train_loss:.4f} val_f1={val_f1:.3f}",
                flush=True,
            )
            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save(model.state_dict(), checkpoint)

    return checkpoint, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--model", choices=tuple(MODEL_CONFIG), action="append")
    args = parser.parse_args()
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Cleaned manifest not found: {MANIFEST}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(MANIFEST)
    if set(frame["kelas"].unique()) != set(CLASSES):
        raise ValueError("Manifest class labels do not match the four expected classes.")
    if not frame["path"].map(lambda path: Path(path).is_file()).all():
        raise FileNotFoundError("One or more image paths in the cleaned manifest are missing.")

    class_to_index = {name: index for index, name in enumerate(CLASSES)}
    frame["y"] = frame["kelas"].map(class_to_index)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    metrics_path = OUTPUT / "metrics_by_seed.csv"
    history_path = OUTPUT / "epoch_history.csv"
    metric_rows = (
        pd.read_csv(metrics_path).to_dict("records")
        if metrics_path.exists()
        else []
    )
    completed = {(int(row["seed"]), row["model"]) for row in metric_rows}
    seeds = args.seed or list(SEEDS)
    models = args.model or list(MODEL_CONFIG)
    for seed in seeds:
        train_df, remaining = train_test_split(
            frame, test_size=0.30, stratify=frame["y"], random_state=seed
        )
        val_df, test_df = train_test_split(
            remaining,
            test_size=0.50,
            stratify=remaining["y"],
            random_state=seed,
        )
        counts = train_df["y"].value_counts().reindex(range(len(CLASSES))).values
        class_weights = torch.tensor(
            counts.sum() / (len(counts) * counts),
            dtype=torch.float32,
            device=device,
        )
        majority_index = int(train_df["y"].value_counts().idxmax())
        test_loader = DataLoader(
            SkinDataset(test_df, EVAL_TRANSFORM),
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=device.type == "cuda",
        )

        for name in models:
            if (seed, name) in completed:
                print(f"[{name} seed={seed}] already complete; skipping", flush=True)
                continue
            checkpoint, history = train_model(
                name, seed, train_df, val_df, class_weights, device
            )
            model = timm.create_model(
                name, pretrained=False, num_classes=len(CLASSES)
            ).to(device)
            model.load_state_dict(torch.load(checkpoint, map_location=device))
            y_test, pred_test = predict(model, test_loader, device)
            baseline_prediction = np.full_like(y_test, majority_index)
            metric_row = {
                "seed": seed,
                "model": name,
                "test_count": len(test_df),
                "majority_class": CLASSES[majority_index],
                "majority_baseline_acc": float(
                    (y_test == baseline_prediction).mean()
                ),
                "test_acc": float((y_test == pred_test).mean()),
                "test_macro_f1": f1_score(
                    y_test, pred_test, average="macro", zero_division=0
                ),
            }
            metric_rows.append(metric_row)
            pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
            history_frame = pd.DataFrame(history)
            if history_path.exists():
                history_frame = pd.concat(
                    [pd.read_csv(history_path), history_frame], ignore_index=True
                )
            history_frame.to_csv(history_path, index=False)
            completed.add((seed, name))
            print(
                f"[{name} seed={seed}] test_acc={metric_row['test_acc']:.3f} "
                f"test_macro_f1={metric_row['test_macro_f1']:.3f}",
                flush=True,
            )

    results = pd.DataFrame(metric_rows)
    aggregates = (
        results.groupby("model")
        .agg(
            test_acc_mean=("test_acc", "mean"),
            test_acc_std=("test_acc", "std"),
            test_macro_f1_mean=("test_macro_f1", "mean"),
            test_macro_f1_std=("test_macro_f1", "std"),
            majority_baseline_acc_mean=("majority_baseline_acc", "mean"),
        )
        .reset_index()
    )
    aggregates.to_csv(OUTPUT / "mean_std.csv", index=False)
    print(aggregates.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
