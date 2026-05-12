#!/usr/bin/env python3
"""
Train a simple image-to-(lat,lon) regression model.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms


class GeoDataset(Dataset):
    def __init__(self, metadata_path: Path, image_size: int) -> None:
        self.samples: List[Tuple[Path, torch.Tensor]] = []
        root = metadata_path.parent
        with metadata_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "image_path" not in obj or "latitude" not in obj or "longitude" not in obj:
                    continue
                img = Path(obj["image_path"])
                if not img.is_absolute():
                    img = root / img
                if not img.exists():
                    continue
                target = torch.tensor(
                    [float(obj["latitude"]), float(obj["longitude"])], dtype=torch.float32
                )
                self.samples.append((img, target))

        if not self.samples:
            raise ValueError("No valid samples found in metadata.")

        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image_path, target = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        return self.transform(image), target


class SmallGeoCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.regressor(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train geolocation model from metadata jsonl.")
    parser.add_argument("--metadata", required=True, help="Path to metadata.jsonl")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-model", default="models/geolocation_model.pt")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total = 0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            preds = model(images)
            loss = criterion(preds, targets)
            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total += batch_size
    return total_loss / max(1, total)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    metadata_path = Path(args.metadata)
    dataset = GeoDataset(metadata_path=metadata_path, image_size=args.image_size)

    val_size = int(len(dataset) * max(0.05, min(0.5, args.val_ratio)))
    train_size = len(dataset) - val_size
    if train_size <= 0:
        raise ValueError("Dataset too small for train/val split.")

    train_set, val_set = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallGeoCNN().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val = float("inf")
    output_path = Path(args.output_model)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            preds = model(images)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            seen += batch_size

        train_loss = running_loss / max(1, seen)
        val_loss = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch}/{args.epochs} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "image_size": args.image_size,
                    "best_val_loss": best_val,
                },
                output_path,
            )

    print(f"Training done. Best val loss={best_val:.6f}. Model saved to {output_path.as_posix()}")


if __name__ == "__main__":
    main()
