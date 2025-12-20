import argparse
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from .utils import load_config, set_seed, get_device
from .data import load_classes
from .models import build_model
from .transforms import get_transforms, IMAGENET_MEAN, IMAGENET_STD


def parse_args():
    parser = argparse.ArgumentParser(description="Single-image inference with visualization.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best.pt")
    parser.add_argument("--image", type=str, required=True, help="Path to X-ray image")
    parser.add_argument("--output", type=str, default=None, help="Path to save visualization (default: same as image with _prediction.png)")
    parser.add_argument("--no-display", action="store_true", help="Don't display the plot, only save it")
    return parser.parse_args()


def denormalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Denormalize image tensor for visualization."""
    tensor = tensor.clone()
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor.clamp_(0, 1)


def visualize_prediction(original_img, probs, classes, top_idx, output_path=None, display=True):
    """Create a visualization of the prediction."""
    fig = plt.figure(figsize=(14, 6))
    
    # Left side: Original image
    ax1 = plt.subplot(1, 2, 1)
    ax1.imshow(original_img, cmap='gray' if len(original_img.shape) == 2 else None)
    ax1.set_title(f"Input X-ray Image", fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    # Right side: Probability bar chart
    ax2 = plt.subplot(1, 2, 2)
    
    # Sort probabilities for better visualization
    sorted_indices = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_indices]
    sorted_classes = [classes[i] for i in sorted_indices]
    
    # Create color map: green for top prediction, others in gradient
    colors = ['#2ecc71' if i == 0 else '#3498db' if i == 1 else '#95a5a6' for i in range(len(sorted_probs))]
    
    bars = ax2.barh(range(len(sorted_probs)), sorted_probs * 100, color=colors)
    
    # Highlight the top prediction
    bars[0].set_color('#27ae60')
    bars[0].set_edgecolor('black')
    bars[0].set_linewidth(2)
    
    # Add value labels on bars
    for i, (bar, prob) in enumerate(zip(bars, sorted_probs)):
        width = prob * 100
        ax2.text(width + 1, i, f'{prob*100:.2f}%', 
                va='center', fontsize=11, fontweight='bold' if i == 0 else 'normal')
    
    ax2.set_yticks(range(len(sorted_probs)))
    ax2.set_yticklabels(sorted_classes, fontsize=12)
    ax2.set_xlabel('Probability (%)', fontsize=12, fontweight='bold')
    ax2.set_xlim(0, 105)
    ax2.set_title('Prediction Probabilities', fontsize=14, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Add prediction text at the top
    predicted_class = sorted_classes[0]
    confidence = sorted_probs[0] * 100
    fig.suptitle(f'Prediction: {predicted_class.upper()} ({confidence:.2f}% confidence)', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save if output path provided
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ Visualization saved to: {output_path}")
    
    # Display
    if display:
        plt.show()
    else:
        plt.close()
    
    return fig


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

    # Load and preprocess image
    transform = get_transforms(cfg["dataset"]["img_size"], train=False)
    img_path = Path(args.image)
    
    if not img_path.exists():
        print(f"Error: Image not found at {img_path}")
        return
    
    # Load original image for visualization
    with Image.open(img_path) as img:
        original_img = img.convert("RGB")
        original_array = np.array(original_img)
        
        # Preprocess for model
        tensor = transform(original_img).unsqueeze(0).to(device)
    
    # Make prediction
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().squeeze(0)
    
    top_idx = probs.argmax().item()
    probs_list = probs.tolist()
    
    # Print results to console
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    print(f"Image: {img_path.name}")
    print(f"\nPredicted Class: {classes[top_idx].upper()}")
    print(f"Confidence: {probs_list[top_idx]*100:.2f}%")
    print("\nAll Class Probabilities:")
    print("-"*60)
    for cls, prob in zip(classes, probs_list):
        marker = "✓" if cls == classes[top_idx] else " "
        print(f"{marker} {cls:25s}: {prob*100:6.2f}%")
    print("="*60 + "\n")
    
    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = img_path.parent / f"{img_path.stem}_prediction.png"
    
    # Create visualization
    visualize_prediction(original_array, np.array(probs_list), classes, top_idx, 
                       output_path=str(output_path), display=not args.no_display)


if __name__ == "__main__":
    main()


