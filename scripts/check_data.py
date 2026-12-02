"""Visual and numeric checks for DermaSRDataset.

Run from the repository root:
    python scripts/check_data.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from medmnist import INFO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.dataset import DermaSRDataset

MODES = ("bicubic", "blur_noise")
N_SHOW = 10
FIGURES = ROOT / "figures"


def class_names():
    labels = INFO["dermamnist"]["label"]
    return {int(k): labels[str(k)] for k in labels}


def preview_indices(labels, n):
    """One image per class, then the next images, so the sheet is not only nevi."""
    labels = [int(y) for y in labels]
    chosen = []
    for class_id in sorted(set(labels)):
        chosen.append(labels.index(class_id))
        if len(chosen) == n:
            return chosen
    cursor = 0
    while len(chosen) < n:
        if cursor not in chosen:
            chosen.append(cursor)
        cursor += 1
    return chosen


def show_lr(lr, side):
    up = F.interpolate(lr.unsqueeze(0), size=(side, side), mode="nearest").squeeze(0)
    return up.permute(1, 2, 0).numpy()


def check_sample(lr, hr, label):
    assert isinstance(label, int), type(label)
    assert tuple(lr.shape) == (3, 32, 32), tuple(lr.shape)
    assert tuple(hr.shape) == (3, 128, 128), tuple(hr.shape)
    assert float(lr.min()) >= 0.0 and float(lr.max()) <= 1.0
    assert float(hr.min()) >= 0.0 and float(hr.max()) <= 1.0


def check_reproducible(dataset, index):
    first, _, _ = dataset[index]
    second, _, _ = dataset[index]
    assert torch.equal(first, second), index


def save_pairs(datasets, indices, names):
    side = datasets["bicubic"][indices[0]][1].shape[-1]
    fig, axes = plt.subplots(4, len(indices), figsize=(2.1 * len(indices), 8.6))
    row_titles = (
        "bicubic LR (nearest x4)",
        "bicubic HR",
        "blur_noise LR (nearest x4)",
        "blur_noise HR",
    )
    for col, index in enumerate(indices):
        panels = {}
        for mode in MODES:
            lr, hr, label = datasets[mode][index]
            check_sample(lr, hr, label)
            panels[mode] = (lr, hr, label)
        assert panels["bicubic"][2] == panels["blur_noise"][2]
        label = panels["bicubic"][2]
        rows = (
            show_lr(panels["bicubic"][0], side),
            panels["bicubic"][1].permute(1, 2, 0).numpy(),
            show_lr(panels["blur_noise"][0], side),
            panels["blur_noise"][1].permute(1, 2, 0).numpy(),
        )
        for row, image in enumerate(rows):
            axes[row, col].imshow(np.clip(image, 0.0, 1.0))
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(f"#{index}\n{names[label]}", fontsize=8)
            if col == 0:
                axes[row, col].set_ylabel(row_titles[row], fontsize=8)
    fig.tight_layout()
    path = FIGURES / "check_pairs.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"wrote {path}")


def save_histogram(names):
    splits = ("train", "val", "test")
    class_ids = sorted(names)
    counts = []
    for split in splits:
        labels = DermaSRDataset(split, "bicubic").labels
        counts.append([(labels == class_id).sum() for class_id in class_ids])
    x = np.arange(len(class_ids))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, split in enumerate(splits):
        ax.bar(x + (i - 1) * width, counts[i], width, label=split)
    ax.set_xticks(x)
    ax.set_xticklabels([names[c] for c in class_ids], rotation=25, ha="right")
    ax.set_ylabel("images")
    ax.set_title("DermaMNIST class counts per split")
    ax.legend()
    fig.tight_layout()
    path = FIGURES / "class_hist.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"wrote {path}")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    names = class_names()
    datasets = {mode: DermaSRDataset("train", mode) for mode in MODES}
    indices = preview_indices(datasets["bicubic"].labels, N_SHOW)
    for index in indices:
        check_reproducible(datasets["blur_noise"], index)
    # Val and test stay deterministic as well: same index, same noisy LR.
    for split in ("val", "test"):
        check_reproducible(DermaSRDataset(split, "blur_noise"), 0)
        lr, hr, label = DermaSRDataset(split, "bicubic")[0]
        check_sample(lr, hr, label)
    save_pairs(datasets, indices, names)
    save_histogram(names)
    print("asserts passed")


if __name__ == "__main__":
    main()
