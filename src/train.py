import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import pandas as pd

from .utils import load_config, set_seed, get_device
from .data import create_dataloaders, load_classes
from .models import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train chest X-ray classifier.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--epochs-per-chunk", type=int, default=10, help="Number of epochs per training chunk.")
    parser.add_argument("--resume", action="store_true", help="Resume from best checkpoint.")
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


def load_checkpoint(model, optimizer, ckpt_path, device):
    """Load checkpoint and return epoch info."""
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt.get("epoch", 0), ckpt.get("best_val_acc", 0.0)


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

    # Compute class weights for weighted loss
    train_df = pd.read_csv(cfg["dataset"]["train_csv"])
    class_counts = train_df["label"].value_counts().to_dict()
    total_samples = len(train_df)
    class_weights = torch.tensor([
        1.0 / class_counts.get(cls, 1) * total_samples / len(classes)
        for cls in classes
    ], dtype=torch.float32).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = AdamW(model.parameters(), lr=cfg["train"]["lr"],
                      weight_decay=cfg["train"].get("weight_decay", 0.0))
    
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, 
                                   verbose=True, min_lr=1e-6)

    ckpt_dir = Path(cfg["train"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    best_ckpt_path = ckpt_dir / "best.pt"
    total_epochs = cfg["train"]["epochs"]
    epochs_per_chunk = args.epochs_per_chunk
    
    # Initialize or resume
    start_epoch = 1
    best_val_acc = 0.0
    total_epochs_completed = 0
    
    if args.resume and best_ckpt_path.exists():
        print(f"\n{'='*60}")
        print(f"Resuming from best checkpoint: {best_ckpt_path}")
        epoch_num, best_val_acc = load_checkpoint(model, optimizer, best_ckpt_path, device)
        total_epochs_completed = epoch_num
        start_epoch = 1  # Start from epoch 1 of current chunk
        print(f"Resumed: Completed {total_epochs_completed} total epochs, best val acc: {best_val_acc:.4f}")
        print(f"{'='*60}\n")
    
    # Train in chunks
    while total_epochs_completed < total_epochs:
        chunk_epochs = min(epochs_per_chunk, total_epochs - total_epochs_completed)
        print(f"\n{'='*60}")
        print(f"Training chunk: Epochs {total_epochs_completed + 1} to {total_epochs_completed + chunk_epochs} (of {total_epochs})")
        print(f"{'='*60}")
        
        chunk_best_val_acc = best_val_acc
        patience = cfg["train"].get("early_stop_patience", 5)
        patience_ctr = 0
        
        for epoch in range(start_epoch, chunk_epochs + 1):
            current_epoch = total_epochs_completed + epoch
            print(f"\nEpoch {current_epoch}/{total_epochs} (Chunk epoch {epoch}/{chunk_epochs})")
            
            train_loss, train_acc = train_epoch(model, loaders["train"], criterion, optimizer, device)
            val_loss, val_acc = evaluate(model, loaders["valid"], criterion, device, phase="Valid")
            print(f"Train loss {train_loss:.4f} acc {train_acc:.4f} | Val loss {val_loss:.4f} acc {val_acc:.4f}")
            
            scheduler.step(val_acc)
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Learning rate: {current_lr:.6f}")

            if val_acc > chunk_best_val_acc:
                chunk_best_val_acc = val_acc
                best_val_acc = val_acc
                patience_ctr = 0
                torch.save({
                    "epoch": current_epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_val_acc": best_val_acc,
                    "config": cfg,
                    "classes": classes,
                }, best_ckpt_path)
                print(f"✓ Saved new best checkpoint (val_acc: {val_acc:.4f})")
            else:
                patience_ctr += 1
                if patience_ctr >= patience:
                    print("Early stopping triggered in this chunk.")
                    break
        
        total_epochs_completed += chunk_epochs
        
        # After chunk, reload best model for next chunk
        if best_ckpt_path.exists() and total_epochs_completed < total_epochs:
            print(f"\n{'='*60}")
            print(f"Chunk complete! Best val acc: {chunk_best_val_acc:.4f}")
            print(f"Total epochs completed: {total_epochs_completed}/{total_epochs}")
            print(f"Reloading best model for next chunk...")
            print(f"{'='*60}\n")
            load_checkpoint(model, optimizer, best_ckpt_path, device)
            start_epoch = 1  # Reset for next chunk
        else:
            break
    
    print(f"\n{'='*60}")
    print(f"Training complete! Total epochs: {total_epochs_completed}")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best model saved to: {best_ckpt_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()


