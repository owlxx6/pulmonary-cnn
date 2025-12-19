# Pulmonary X-ray Classification (COVIDx, PyTorch, CPU)

Pipeline to train a 4-class chest X-ray classifier (normal, pneumonia_viral,
pneumonia_bacterial, covid19) using transfer learning (ResNet18 by default)
on COVIDx-style data splits. Designed for CPU-only environments; enables
weighted sampling to mitigate class imbalance.

## Project layout
- `configs/config.yaml` – training/eval hyperparameters and paths
- `data/covidx/{train,valid,test}/<class>/...` – expected folder layout
- `outputs/checkpoints/` – saved model weights
- `outputs/reports/` – metrics and plots
- `scripts/prepare_covidx.py` – create class mapping + metadata CSV from folders
- `src/` – core code (data, transforms, model, training, evaluation, inference)

## Setup
```bash
cd /Users/administrateur/Documents/pulmonary-cnn
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset preparation (COVIDx layout)
1) Download/obtain COVIDx images and organize into:
```
data/covidx/
  train/{normal,pneumonia_viral,pneumonia_bacterial,covid19}/
  valid/{normal,pneumonia_viral,pneumonia_bacterial,covid19}/
  test/{normal,pneumonia_viral,pneumonia_bacterial,covid19}/
```
2) Generate metadata CSVs (train/valid/test) and class mapping:
```bash
source .venv/bin/activate
python scripts/prepare_covidx.py \
  --root data/covidx \
  --train-split 0.7 --valid-split 0.15 --test-split 0.15 \
  --seed 42
```
This scans the folders, writes `data/covidx/metadata_{train,valid,test}.csv`,
and `configs/classes.yaml`.

## Train (CPU)
```bash
source .venv/bin/activate
python -m src.train --config configs/config.yaml
```

## Evaluate on test set
```bash
python -m src.evaluate --config configs/config.yaml --split test
```

## Single-image inference
```bash
python -m src.infer --config configs/config.yaml --image /path/to/xray.png
```

## Notes
- Mixed precision is disabled by default for CPU; set `mixed_precision: false`.
- Adjust `num_workers` in the config based on CPU cores.
- If dataset class names differ, update folder names or edit `configs/classes.yaml`.


