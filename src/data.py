from pathlib import Path
from typing import Dict, List
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import yaml

from .transforms import get_transforms


def load_classes(classes_yaml: str) -> List[str]:
    with open(classes_yaml, "r") as f:
        data = yaml.safe_load(f)
    return data["classes"]


class ChestXrayDataset(Dataset):
    def __init__(self, csv_path: str, classes_yaml: str, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        self.classes = load_classes(classes_yaml)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = Path(row["filepath"])
        label = self.class_to_idx[row["label"]]
        with Image.open(img_path) as img:
            img = img.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def make_sampler(dataset: ChestXrayDataset):
    # Compute class weights to balance samples per class
    labels = dataset.df["label"].tolist()
    class_counts = {}
    for lbl in labels:
        class_counts[lbl] = class_counts.get(lbl, 0) + 1
    weights = [1.0 / class_counts[lbl] for lbl in labels]
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


def create_dataloaders(cfg) -> Dict[str, DataLoader]:
    img_size = cfg["dataset"]["img_size"]
    classes_yaml = cfg["dataset"]["classes"]
    batch_size = cfg["train"]["batch_size"]
    num_workers = cfg["dataset"]["num_workers"]

    train_ds = ChestXrayDataset(cfg["dataset"]["train_csv"], classes_yaml, get_transforms(img_size, train=True))
    valid_ds = ChestXrayDataset(cfg["dataset"]["valid_csv"], classes_yaml, get_transforms(img_size, train=False))
    test_ds = ChestXrayDataset(cfg["dataset"]["test_csv"], classes_yaml, get_transforms(img_size, train=False))

    use_balancer = cfg["dataset"].get("balance_sampler", False)
    sampler = make_sampler(train_ds) if use_balancer else None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=not sampler, sampler=sampler,
                              num_workers=num_workers, pin_memory=False)
    valid_loader = DataLoader(valid_ds, batch_size=cfg["eval"]["batch_size"], shuffle=False,
                              num_workers=num_workers, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=cfg["eval"]["batch_size"], shuffle=False,
                             num_workers=num_workers, pin_memory=False)

    return {"train": train_loader, "valid": valid_loader, "test": test_loader}


