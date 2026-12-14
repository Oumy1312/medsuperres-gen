"""Paires DermaMNIST (LR, HR, étiquette). Pas d'augmentation aléatoire.

En mode blur_noise, graine = 1234 + indice de l'image.
Le bicubique n'ajoute pas de bruit.
"""
import numpy as np
import torch
import yaml
from medmnist import DermaMNIST
from torch.utils.data import Dataset

from utils.degrade import degrade

DATA_ROOT = "data"


class DermaSRDataset(Dataset):
    def __init__(self, split, mode, config_path="configs/data.yaml"):
        with open(config_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.split = split
        self.mode = mode
        self.config_path = config_path

        source = DermaMNIST(
            split=split,
            download=False,
            size=int(self.cfg["size_hr"]),
            root=DATA_ROOT,
        )
        self.images = source.imgs
        self.labels = np.asarray(source.labels).reshape(-1)

    def __len__(self):
        return int(self.labels.shape[0])

    def __getitem__(self, index):
        image = np.ascontiguousarray(self.images[index])
        hr = torch.from_numpy(image).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
        seed = None
        if self.mode == "blur_noise":
            # graine = 1234 + indice de l'image (noise_seed du YAML + index).
            seed = int(self.cfg["noise_seed"]) + int(index)
        lr = degrade(hr, self.mode, seed=seed, config_path=self.config_path)
        label = int(self.labels[index])
        return lr, hr, label
