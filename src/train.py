import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

from .utils import load_config, set_seed, get_device
from .data import create_dataloaders, load_classes
from .models import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train chest X-ray classifier.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    return parser.parse_args()


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for imgs, labels in tqdm(loader, desc="Train", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device, phase="Valid"):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc=phase, leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "cpu"))

    loaders = create_dataloaders(cfg)
    classes = load_classes(cfg["dataset"]["classes"])

    model = build_model(cfg["model"]["name"], num_classes=len(classes),
                        pretrained=cfg["model"].get("pretrained", True),
                        dropout=cfg["model"].get("dropout", 0.0)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=cfg["train"]["lr"],
                      weight_decay=cfg["train"].get("weight_decay", 0.0))

    best_val_acc = 0.0
    patience = cfg["train"].get("early_stop_patience", 5)
    patience_ctr = 0

    ckpt_dir = Path(cfg["train"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        print(f"\nEpoch {epoch}/{cfg['train']['epochs']}")
        train_loss, train_acc = train_epoch(model, loaders["train"], criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, loaders["valid"], criterion, device, phase="Valid")
        print(f"Train loss {train_loss:.4f} acc {train_acc:.4f} | Val loss {val_loss:.4f} acc {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_ctr = 0
            ckpt_path = ckpt_dir / "best.pt"
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_acc": val_acc,
                "config": cfg,
                "classes": classes,
            }, ckpt_path)
            print(f"Saved new best checkpoint to {ckpt_path}")
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print("Early stopping triggered.")
                break


if __name__ == "__main__":
    main()


