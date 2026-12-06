import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "ProjectML_Kulit" / "results_sd198_cleaned"
DEPLOYMENT_DIR = RESULTS_DIR / "deployment_trainval"
CLASSES_FILE = RESULTS_DIR / "classes.json"
SPLIT_FILE = RESULTS_DIR / "split.csv"
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0 if os.name == "nt" else 2
HEAD_EPOCHS = 3
FINETUNE_EPOCHS = 20
HEAD_LR = 1e-3
CLASSIFIER_LR = 1e-4
BACKBONE_LR = {
    "efficientnet_b0": 1e-5,
    "resnet50": 5e-5,
}
SEED = 42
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


class SkinDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform: transforms.Compose):
        self.paths = frame["path"].tolist()
        self.labels = frame["y"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
            return self.transform(image), self.labels[index]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_training_frame(classes: list[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    if not SPLIT_FILE.is_file():
        raise FileNotFoundError(f"Split file not found: {SPLIT_FILE}")
    frame = pd.read_csv(SPLIT_FILE)
    required = {"path", "kelas", "split"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{SPLIT_FILE} must include {sorted(required)}")
    if not frame["split"].isin({"train", "val", "test"}).all():
        raise ValueError("Unexpected value in the split column.")

    class_to_index = {name: index for index, name in enumerate(classes)}
    train_frame = frame[frame["split"].isin({"train", "val"})].copy()
    if set(train_frame["kelas"].unique()) != set(classes):
        raise ValueError("Train+validation data must contain all configured classes.")

    def resolve_path(value: str) -> str:
        path = Path(value)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            raise FileNotFoundError(f"Image referenced by split file is missing: {path}")
        return str(path)

    train_frame["path"] = train_frame["path"].map(resolve_path)
    train_frame["y"] = train_frame["kelas"].map(class_to_index)
    return train_frame, class_to_index


def train_model(name: str, train_loader: DataLoader, class_weights, device):
    seed_everything(SEED)
    model = timm.create_model(name, pretrained=True, num_classes=4).to(device)
    classifier = list(model.get_classifier().parameters())
    classifier_ids = {id(parameter) for parameter in classifier}
    backbone = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in classifier_ids
    ]
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in classifier:
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(
        classifier, lr=HEAD_LR, weight_decay=1e-4
    )

    history = []
    stages = [
        ("head", HEAD_EPOCHS, optimizer),
        (
            "finetune",
            FINETUNE_EPOCHS,
            torch.optim.AdamW(
                [
                    {"params": backbone, "lr": BACKBONE_LR[name]},
                    {"params": classifier, "lr": CLASSIFIER_LR},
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

            epoch_loss = running_loss / len(train_loader.dataset)
            history.append(
                {
                    "model": name,
                    "seed": SEED,
                    "stage": stage,
                    "epoch": epoch + 1,
                    "train_loss": epoch_loss,
                }
            )
            print(
                f"[{name}] {stage} {epoch + 1}/{epochs} "
                f"train_loss={epoch_loss:.4f}",
                flush=True,
            )

    return model, history


def main():
    if not CLASSES_FILE.is_file():
        raise FileNotFoundError(f"Classes file not found: {CLASSES_FILE}")
    classes = json.loads(CLASSES_FILE.read_text(encoding="utf-8"))
    if len(classes) != 4:
        raise ValueError(f"Expected 4 classes; got {len(classes)}.")

    train_frame, class_to_index = load_training_frame(classes)
    counts = (
        train_frame["y"].value_counts().reindex(range(len(classes))).to_numpy()
    )
    if np.any(counts == 0):
        raise ValueError("Train+validation split is missing a class.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_weights = torch.tensor(
        counts.sum() / (len(counts) * counts),
        dtype=torch.float32,
        device=device,
    )
    loader = DataLoader(
        SkinDataset(train_frame, TRAIN_TRANSFORM),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    DEPLOYMENT_DIR.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset": "SD-198 filtered four-class subset",
        "classes": classes,
        "train_plus_validation_images": len(train_frame),
        "test_split_excluded": True,
        "seed": SEED,
        "head_epochs": HEAD_EPOCHS,
        "finetune_epochs": FINETUNE_EPOCHS,
        "head_lr": HEAD_LR,
        "classifier_lr": CLASSIFIER_LR,
        "backbone_lr": BACKBONE_LR,
    }
    all_history = []

    for name in ("resnet50", "efficientnet_b0"):
        print(
            f"Training {name} on {len(train_frame)} train+validation images; "
            f"test images are excluded.",
            flush=True,
        )
        model, history = train_model(name, loader, class_weights, device)
        all_history.extend(history)
        checkpoint = DEPLOYMENT_DIR / f"{name}_trainval.pt"
        temporary_checkpoint = checkpoint.with_suffix(".pt.tmp")
        torch.save(model.state_dict(), temporary_checkpoint)
        temporary_checkpoint.replace(checkpoint)
        print(f"Saved deployment checkpoint: {checkpoint}", flush=True)

    pd.DataFrame(all_history).to_csv(DEPLOYMENT_DIR / "history.csv", index=False)
    (DEPLOYMENT_DIR / "classes.json").write_text(
        json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (DEPLOYMENT_DIR / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Final deployment models trained. No test-set metrics were computed.")


if __name__ == "__main__":
    main()
