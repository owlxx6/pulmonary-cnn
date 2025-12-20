from flask import Flask, render_template, request, jsonify, send_from_directory
import os
from pathlib import Path
import torch
import numpy as np
from PIL import Image
import base64
from io import BytesIO
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

from src.utils import load_config, set_seed, get_device
from src.data import load_classes
from src.models import build_model
from src.transforms import get_transforms

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULTS_FOLDER'] = 'static/results'

# Create necessary directories
Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)
Path(app.config['RESULTS_FOLDER']).mkdir(parents=True, exist_ok=True)

# Global model variables
model = None
classes = None
device = None
transform = None


def load_model():
    """Load the trained model once at startup."""
    global model, classes, device, transform
    
    cfg = load_config("configs/config.yaml")
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "cpu"))
    
    classes = load_classes(cfg["dataset"]["classes"])
    model = build_model(
        cfg["model"]["name"],
        num_classes=len(classes),
        pretrained=cfg["model"].get("pretrained", True),
        dropout=cfg["model"].get("dropout", 0.0)
    ).to(device)
    
    checkpoint_path = "outputs/checkpoints/best.pt"
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    
    transform = get_transforms(cfg["dataset"]["img_size"], train=False)
    print("✓ Model loaded successfully!")


def predict_image(image_file):
    """Make prediction on uploaded image."""
    # Load and preprocess image
    img = Image.open(image_file).convert("RGB")
    original_array = np.array(img)
    
    # Preprocess for model
    tensor = transform(img).unsqueeze(0).to(device)
    
    # Make prediction
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().squeeze(0)
    
    probs_list = probs.tolist()
    top_idx = probs.argmax().item()
    
    return {
        'predicted_class': classes[top_idx],
        'confidence': float(probs_list[top_idx]),
        'all_probs': {cls: float(prob) for cls, prob in zip(classes, probs_list)},
        'original_image': original_array
    }


def create_visualization(original_img, probs_dict, predicted_class):
    """Create visualization and return as base64 string."""
    fig = plt.figure(figsize=(14, 6))
    
    # Left side: Original image
    ax1 = plt.subplot(1, 2, 1)
    ax1.imshow(original_img, cmap='gray' if len(original_img.shape) == 2 else None)
    ax1.set_title("Input X-ray Image", fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    # Right side: Probability bar chart
    ax2 = plt.subplot(1, 2, 2)
    
    # Sort probabilities
    sorted_items = sorted(probs_dict.items(), key=lambda x: x[1], reverse=True)
    sorted_classes = [item[0] for item in sorted_items]
    sorted_probs = [item[1] for item in sorted_items]
    
    # Create color map
    colors = ['#27ae60' if cls == predicted_class else '#3498db' if i == 1 else '#95a5a6' 
              for i, cls in enumerate(sorted_classes)]
    
    bars = ax2.barh(range(len(sorted_probs)), [p * 100 for p in sorted_probs], color=colors)
    
    # Highlight top prediction
    bars[0].set_edgecolor('black')
    bars[0].set_linewidth(2)
    
    # Add value labels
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
    confidence = sorted_probs[0] * 100
    fig.suptitle(f'Prediction: {predicted_class.upper()} ({confidence:.2f}% confidence)',
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Convert to base64
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    plt.close()
    
    return image_base64


@app.route('/')
def index():
    """Main page with upload form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        # Make prediction
        result = predict_image(file)
        
        # Create visualization
        viz_base64 = create_visualization(
            result['original_image'],
            result['all_probs'],
            result['predicted_class']
        )
        
        return jsonify({
            'success': True,
            'predicted_class': result['predicted_class'],
            'confidence': round(result['confidence'] * 100, 2),
            'all_probs': {k: round(v * 100, 2) for k, v in result['all_probs'].items()},
            'visualization': viz_base64
        })
    
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'classes': classes if classes else None
    })


if __name__ == '__main__':
    print("Loading model...")
    load_model()
    print("Starting Flask server...")
    port = 5001
    print(f"Open your browser and go to: http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, debug=True)

