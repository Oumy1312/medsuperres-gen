"""Download DermaMNIST 128 and record the official train / val / test indices.

Outputs
    splits/train.txt, splits/val.txt, splits/test.txt
        one official index per line (0 .. n-1 in that split)
    stats.json
        image counts per class and per split
"""
import json
import os

import numpy as np
from medmnist import INFO, DermaMNIST

SIZE = 128
SPLITS = ("train", "val", "test")
DATA_ROOT = "data"
SPLITS_DIR = "splits"
STATS_PATH = "stats.json"


def main():
    os.makedirs(DATA_ROOT, exist_ok=True)
    os.makedirs(SPLITS_DIR, exist_ok=True)

    label_names = INFO["dermamnist"]["label"]
    class_ids = sorted(int(k) for k in label_names)
    stats = {
        "dataset": "DermaMNIST",
        "source": "MedMNIST+",
        "size": SIZE,
        "classes": {str(c): label_names[str(c)] for c in class_ids},
        "partitions": {},
    }

    for split in SPLITS:
        ds = DermaMNIST(split=split, download=True, size=SIZE, root=DATA_ROOT)
        labels = np.asarray(ds.labels).reshape(-1).astype(np.int64)
        indices = np.arange(len(labels), dtype=np.int64)

        path = os.path.join(SPLITS_DIR, f"{split}.txt")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(str(int(i)) for i in indices))
            f.write("\n")

        counts = np.bincount(labels, minlength=len(class_ids))
        stats["partitions"][split] = {
            "n_images": int(len(labels)),
            "per_class": {str(c): int(counts[c]) for c in class_ids},
        }
        print(f"{split:5s}: {len(labels):5d} images")

    with open(STATS_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
        f.write("\n")

    train = stats["partitions"]["train"]["per_class"]
    majority = max(train, key=lambda c: train[c])
    print(f"majority class in train: {majority} {label_names[majority]} ({train[majority]})")
    print(f"wrote {STATS_PATH}")


if __name__ == "__main__":
    main()
