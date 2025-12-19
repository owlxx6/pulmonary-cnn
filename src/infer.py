import argparse
from pathlib import Path
import torch
from PIL import Image

from .utils import load_config, set_seed, get_device
from .data import load_classes
from .models import build_model
from .transforms import get_transforms


def parse_args():
    parser = argparse.ArgumentParser(description="Single-image inference.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best.pt")
    parser.add_argument("--image", type=str, required=True, help="Path to X-ray image")
    return parser.parse_args()


def load_checkpoint(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    return ckpt


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "cpu"))

    classes = load_classes(cfg["dataset"]["classes"])
    model = build_model(cfg["model"]["name"], num_classes=len(classes),
                        pretrained=cfg["model"].get("pretrained", True),
                        dropout=cfg["model"].get("dropout", 0.0)).to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    transform = get_transforms(cfg["dataset"]["img_size"], train=False)
    img_path = Path(args.image)
    with Image.open(img_path) as img:
        img = img.convert("RGB")
        tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().squeeze(0)
    top_idx = probs.argmax().item()
    print(f"Predicted: {classes[top_idx]} (prob={probs[top_idx]:.4f})")
    for cls, prob in zip(classes, probs.tolist()):
        print(f"{cls}: {prob:.4f}")


if __name__ == "__main__":
    main()


