import argparse
import random
from pathlib import Path
import yaml
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare COVIDx-style metadata CSVs.")
    parser.add_argument("--root", type=str, required=True, help="Dataset root with train/valid/test folders.")
    parser.add_argument("--train-split", type=float, default=0.7, help="Train proportion when auto-splitting.")
    parser.add_argument("--valid-split", type=float, default=0.15, help="Valid proportion when auto-splitting.")
    parser.add_argument("--test-split", type=float, default=0.15, help="Test proportion when auto-splitting.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting.")
    parser.add_argument("--classes-file", type=str, default="configs/classes.yaml", help="Output/override classes YAML.")
    return parser.parse_args()


def save_classes(classes, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        yaml.safe_dump({"classes": classes}, f)
    print(f"Saved classes to {path}")


def scan_images(root, classes):
    records = []
    for cls in classes:
        for split in ["train", "valid", "test"]:
            folder = root / split / cls
            if not folder.exists():
                continue
            for img_path in folder.rglob("*"):
                if img_path.is_file() and img_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    records.append({"filepath": str(img_path.resolve()), "label": cls, "split": split})
    return records


def auto_split(records, train_ratio, valid_ratio, test_ratio, seed):
    random.seed(seed)
    by_class = {}
    for rec in records:
        by_class.setdefault(rec["label"], []).append(rec["filepath"])

    split_records = []
    for cls, paths in by_class.items():
        random.shuffle(paths)
        n = len(paths)
        n_train = int(n * train_ratio)
        n_valid = int(n * valid_ratio)
        train_paths = paths[:n_train]
        valid_paths = paths[n_train:n_train + n_valid]
        test_paths = paths[n_train + n_valid:]
        split_records += [{"filepath": p, "label": cls, "split": "train"} for p in train_paths]
        split_records += [{"filepath": p, "label": cls, "split": "valid"} for p in valid_paths]
        split_records += [{"filepath": p, "label": cls, "split": "test"} for p in test_paths]
    return split_records


def main():
    args = parse_args()
    root = Path(args.root)
    assert abs(args.train_split + args.valid_split + args.test_split - 1.0) < 1e-6, "Splits must sum to 1.0"

    # Determine classes from existing YAML or folder names
    if Path(args.classes_file).exists():
        with open(args.classes_file, "r") as f:
            classes = yaml.safe_load(f)["classes"]
    else:
        classes = sorted([p.name for p in (root / "train").iterdir() if p.is_dir()])
        save_classes(classes, args.classes_file)

    # First try to read existing folder-based splits; if missing, auto-split using pooled data
    folder_records = scan_images(root, classes)
    has_explicit_splits = {rec["split"] for rec in folder_records}
    if {"train", "valid", "test"} <= has_explicit_splits:
        df = pd.DataFrame(folder_records)
    else:
        print("Explicit split folders not complete; auto-splitting pooled images.")
        pooled = []
        for cls in classes:
            for split in ["train", "valid", "test"]:
                folder = root / split / cls
                if folder.exists():
                    pooled += [{"filepath": str(p.resolve()), "label": cls} for p in folder.rglob("*") if p.is_file()]
        df = pd.DataFrame(auto_split(pooled, args.train_split, args.valid_split, args.test_split, args.seed))

    for split in ["train", "valid", "test"]:
        split_df = df[df.split == split].reset_index(drop=True)
        out_csv = root / f"metadata_{split}.csv"
        split_df.to_csv(out_csv, index=False)
        print(f"Wrote {len(split_df)} rows to {out_csv}")


if __name__ == "__main__":
    main()


