"""Quatre exemples à indices fixés : LR, bicubique, A0, A, HR, et un zoom.

Les indices sont dans configs/figures.yaml. Ils ont été choisis sur les
étiquettes, pas après lecture des métriques.
Le zoom est centré sur le maximum du gradient de Sobel de l'image HR.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from medmnist import INFO
from skimage.filters import sobel

from etiquette import etiquette_budget
from models.generator import charger_generateur
from utils.dataset import DermaSRDataset


def lire_yaml(chemin):
    """Charge un fichier YAML."""
    with open(chemin, encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def vers_hwc(image):
    """Tenseur CHW [0, 1] vers tableau HWC."""
    return image.detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()


def bicubique_haut(basse, taille):
    """Référence bicubique."""
    return F.interpolate(
        basse.unsqueeze(0), size=(taille, taille), mode="bicubic",
        align_corners=False, antialias=True,
    ).squeeze(0).clamp(0.0, 1.0)


def plus_proche(basse, taille):
    """LR agrandi seulement pour l'affichage."""
    return F.interpolate(
        basse.unsqueeze(0), size=(taille, taille), mode="nearest",
    ).squeeze(0).clamp(0.0, 1.0)


def fenetre_sobel(hr_hwc, cote):
    """Carré de côté `cote` autour du plus fort contour."""
    magnitude = sobel(hr_hwc.mean(axis=2))
    marge = cote // 2
    interieur = magnitude[marge:-marge, marge:-marge]
    y, x = np.unravel_index(int(np.argmax(interieur)), interieur.shape)
    centre_y, centre_x = int(y + marge), int(x + marge)
    return centre_y - marge, centre_x - marge, cote


def recadrer(image, y, x, cote):
    """Extrait le zoom."""
    return image[y:y + cote, x:x + cote]


def main():
    cfg = lire_yaml("configs/figures.yaml")
    eval_cfg = lire_yaml("configs/eval.yaml")
    donnees = lire_yaml(eval_cfg["data_config"])
    taille = int(donnees["size_hr"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jeu = DermaSRDataset("test", "bicubic", config_path=eval_cfg["data_config"])
    noms = {int(k): v for k, v in INFO["dermamnist"]["label"].items()}
    modeles = {}
    for nom in ("A0", "A"):
        modeles[nom] = charger_generateur(
            lire_yaml(eval_cfg["configs"][nom]), eval_cfg["checkpoints"][nom], device,
        )
    indices = [int(i) for i in cfg["zoom_indices"]]
    cote = int(cfg["zoom_window"])
    fig, axes = plt.subplots(len(indices) * 2, 5, figsize=(12, 2.3 * len(indices) * 2))
    titres = ["LR nearest", "bicubique", "A0", "A", "HR"]
    with torch.no_grad():
        for ligne, index in enumerate(indices):
            basse, haute, etiquette = jeu[index]
            basse = basse.to(device)
            haute = haute.to(device)
            panneaux = [
                vers_hwc(plus_proche(basse, taille)),
                vers_hwc(bicubique_haut(basse, taille)),
                vers_hwc(modeles["A0"](basse.unsqueeze(0)).squeeze(0)),
                vers_hwc(modeles["A"](basse.unsqueeze(0)).squeeze(0)),
                vers_hwc(haute),
            ]
            y, x, cote_reel = fenetre_sobel(panneaux[-1], cote)
            for col, image in enumerate(panneaux):
                axes[ligne * 2, col].imshow(np.clip(image, 0, 1))
                axes[ligne * 2 + 1, col].imshow(np.clip(recadrer(image, y, x, cote_reel), 0, 1))
                axes[ligne * 2, col].set_xticks([])
                axes[ligne * 2, col].set_yticks([])
                axes[ligne * 2 + 1, col].set_xticks([])
                axes[ligne * 2 + 1, col].set_yticks([])
                if ligne == 0:
                    axes[0, col].set_title(titres[col], fontsize=9)
            axes[ligne * 2, 0].set_ylabel(
                f"#{index}\n{noms[int(etiquette)]}", fontsize=7,
            )
            axes[ligne * 2 + 1, 0].set_ylabel("zoom bord", fontsize=7)
    label = etiquette_budget(Path(__file__).resolve().parents[1])
    if label:
        fig.suptitle(label)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
    else:
        fig.tight_layout()
    sortie = Path(cfg["zooms"])
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=120)
    plt.close(fig)
    print(f"écrit {sortie}")


if __name__ == "__main__":
    main()
