import random
import yaml
import numpy as np
import torch


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def get_device(cfg_device="cpu"):
    if cfg_device != "cpu" and torch.cuda.is_available():
        return torch.device(cfg_device)
    return torch.device("cpu")


