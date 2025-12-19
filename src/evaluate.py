import argparse
import json
from pathlib import Path
import torch
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

from .utils import load_config, set_seed, get_device
from .data import create_dataloaders, load_classes
from .models import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate chest X-ray classifier.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["train", "valid", "test"])
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best.pt")
    return parser.parse_args()


def load_checkpoint(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    return ckpt


def evaluate_model(model, loader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for imgs, y in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            pred = logits.argmax(dim=1).cpu().tolist()
            preds.extend(pred)
            labels.extend(y.tolist())
    return preds, labels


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

    load_checkpoint(model, args.checkpoint, device)

    preds, labels = evaluate_model(model, loaders[args.split], device)

    report = classification_report(labels, preds, target_names=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(labels, preds, labels=list(range(len(classes))))

    report_dir = Path(cfg["eval"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / f"{args.split}_metrics.json"
    with json_path.open("w") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote metrics to {json_path}")

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    fig_path = report_dir / f"{args.split}_confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(fig_path)
    print(f"Wrote confusion matrix to {fig_path}")


if __name__ == "__main__":
    main()


