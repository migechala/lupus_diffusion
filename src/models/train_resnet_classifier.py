from pathlib import Path
import argparse
import random
import json

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from tqdm import tqdm


class GlomerulusDataset(Dataset):
    def __init__(self, csv_path: str, transform=None, image_root=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        self.image_root = Path(image_root) if image_root else None

        required_columns = {"image_path", "filename", "label_name", "label"}
        missing_columns = required_columns.difference(self.df.columns)
        if missing_columns:
            raise ValueError(
                f"{csv_path} is missing columns: {sorted(missing_columns)}"
            )

        self.image_paths = [self._resolve_image_path(row) for _, row in self.df.iterrows()]
        missing_images = [path for path in self.image_paths if not path.is_file()]
        if missing_images:
            examples = "\n".join(str(path) for path in missing_images[:5])
            raise FileNotFoundError(
                f"Could not find {len(missing_images)} images listed in {csv_path}. "
                f"First missing paths:\n{examples}"
            )

    def _resolve_image_path(self, row):
        csv_path = Path(row["image_path"])
        if csv_path.is_file():
            return csv_path

        if self.image_root is not None:
            portable_path = self.image_root / str(row["label_name"]) / str(row["filename"])
            if portable_path.is_file():
                return portable_path

        return csv_path

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image = Image.open(self.image_paths[idx]).convert("RGB")
        label = int(row["label"])

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_transforms(image_size: int):
    train_tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.10,
            contrast=0.10,
            saturation=0.05,
            hue=0.02,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    eval_tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return train_tfms, eval_tfms


def build_model(model_name: str, pretrained: bool):
    if model_name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, 2)
        return model

    if model_name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, 2)
        return model

    raise ValueError(f"Unknown model: {model_name}")


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    all_labels = []
    all_probs = []
    all_preds = []

    context = torch.enable_grad() if train else torch.no_grad()

    with context:
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)

            total_loss += loss.item() * images.size(0)
            all_labels.extend(labels.detach().cpu().numpy().tolist())
            all_probs.extend(probs.detach().cpu().numpy().tolist())
            all_preds.extend(preds.detach().cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)

    metrics = compute_metrics(all_labels, all_preds, all_probs)
    metrics["loss"] = avg_loss

    return metrics


def compute_metrics(y_true, y_pred, y_prob):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }

    try:
        metrics["auc"] = roc_auc_score(y_true, y_prob)
    except ValueError:
        metrics["auc"] = float("nan")

    return metrics


def evaluate_with_report(model, loader, device):
    model.eval()

    all_labels = []
    all_probs = []
    all_preds = []

    with torch.no_grad():
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)

            all_labels.extend(labels.detach().cpu().numpy().tolist())
            all_probs.extend(probs.detach().cpu().numpy().tolist())
            all_preds.extend(preds.detach().cpu().numpy().tolist())

    metrics = compute_metrics(all_labels, all_preds, all_probs)
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(
        all_labels,
        all_preds,
        target_names=["normal", "sclerosed"],
        digits=4,
    )

    return metrics, cm, report


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", default="data/processed/mendeley_b_grouped")
    parser.add_argument(
        "--image_root",
        default=None,
        help="Portable image root containing normal/ and sclerosed/ directories",
    )
    parser.add_argument("--out_dir", default="runs/resnet_mendeley_b")
    parser.add_argument("--model", default="resnet18", choices=["resnet18", "resnet50"])
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action="store_true")

    args = parser.parse_args()

    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_csv = data_dir / "splits" / "train.csv"
    val_csv = data_dir / "splits" / "val.csv"
    test_csv = data_dir / "splits" / "test.csv"

    train_tfms, eval_tfms = build_transforms(args.image_size)

    train_ds = GlomerulusDataset(
        train_csv, transform=train_tfms, image_root=args.image_root
    )
    val_ds = GlomerulusDataset(
        val_csv, transform=eval_tfms, image_root=args.image_root
    )
    test_ds = GlomerulusDataset(
        test_csv, transform=eval_tfms, image_root=args.image_root
    )

    print(
        f"Loaded datasets: train={len(train_ds)}, val={len(val_ds)}, "
        f"test={len(test_ds)}"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = get_device()
    print("Using device:", device)

    model = build_model(args.model, pretrained=args.pretrained)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_val_auc = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            train=True,
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer=None,
            device=device,
            train=False,
        )

        row = {
            "epoch": epoch,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }

        history.append(row)

        print(json.dumps(row, indent=2))

        if val_metrics["auc"] > best_val_auc:
            # Keep checkpoint metadata compatible with torch.load(weights_only=True).
            best_val_auc = float(val_metrics["auc"])

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "args": vars(args),
                "epoch": epoch,
                "best_val_auc": best_val_auc,
            }

            torch.save(checkpoint, out_dir / "best_model.pt")
            print(f"Saved new best model with val AUC={best_val_auc:.4f}")

        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    print("\nLoading best model for final test evaluation...")
    checkpoint = torch.load(
        out_dir / "best_model.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics, cm, report = evaluate_with_report(model, test_loader, device)

    print("\nTest metrics:")
    print(json.dumps(test_metrics, indent=2))

    print("\nConfusion matrix:")
    print(cm)

    print("\nClassification report:")
    print(report)

    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    np.savetxt(out_dir / "confusion_matrix.txt", cm, fmt="%d")

    with open(out_dir / "classification_report.txt", "w") as f:
        f.write(report)

    print(f"\nSaved results to: {out_dir}")


if __name__ == "__main__":
    main()
