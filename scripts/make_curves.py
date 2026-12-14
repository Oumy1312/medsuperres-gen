"""Courbes de perte et de PSNR de validation, lues dans les log.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from etiquette import etiquette_budget

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml


def lire_yaml(chemin):
    """Charge un fichier YAML."""
    with open(chemin, encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def serie(historique, cle):
    """Points (étape, valeur) pour une clé présente."""
    xs, ys = [], []
    for ligne in historique:
        if cle in ligne and ligne[cle] is not None:
            xs.append(int(ligne["step"]))
            ys.append(float(ligne[cle]))
    return xs, ys


def main():
    cfg = lire_yaml("configs/figures.yaml")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for nom, chemin in cfg["logs"].items():
        journal = json.loads(Path(chemin).read_text(encoding="utf-8"))
        hist = journal["history"]
        xs, perte = serie(hist, "l1")
        axes[0].plot(xs, perte, label=f"{nom} L1")
        if nom == "A":
            xd, perte_d = serie(hist, "loss_d")
            axes[0].plot(xd, perte_d, label="A loss D")
        xp, psnr = serie(hist, "val_psnr")
        axes[1].plot(xp, psnr, marker="o", label=nom)
    axes[0].set_title("Perte d'entraînement")
    axes[0].set_xlabel("itération")
    axes[0].set_ylabel("perte")
    axes[0].legend()
    axes[1].set_title("PSNR de validation")
    axes[1].set_xlabel("itération")
    axes[1].set_ylabel("PSNR")
    axes[1].legend()
    label = etiquette_budget(Path(__file__).resolve().parents[1])
    if label:
        fig.suptitle(label)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
    else:
        fig.tight_layout()
    sortie = Path(cfg["curves"])
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=120)
    plt.close(fig)
    print(f"écrit {sortie}")


if __name__ == "__main__":
    main()
