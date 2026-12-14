"""Quatre pires LPIPS (A0 ou A) et quatre changements de classe SR / HR.

Règle fixée dans le code, pas un choix visuel :
- LPIPS : les quatre plus grandes valeurs de results/per_image.csv pour A0 et A ;
- classe : vote majoritaire des 3 graines. Un cas change si ce vote diffère
  entre HR et A0, ou entre HR et A. On garde les quatre indices au plus fort
  nombre de graines en désaccord.
"""
import csv
import sys
from collections import Counter, defaultdict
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

from etiquette import etiquette_budget
from models.generator import charger_generateur
from utils.dataset import DermaSRDataset


def lire_yaml(chemin):
    """Charge un fichier YAML."""
    with open(chemin, encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def lire_csv(chemin):
    """Lit un CSV en dictionnaires."""
    with Path(chemin).open(encoding="utf-8", newline="") as fichier:
        return list(csv.DictReader(fichier))


def vote(etiquettes):
    """Classe majoritaire."""
    return Counter(etiquettes).most_common(1)[0][0]


def pires_lpips(lignes, n):
    """Quatre pires paires (méthode, index) selon LPIPS."""
    candidats = [l for l in lignes if l["method"] in ("A0", "A")]
    candidats.sort(key=lambda l: float(l["lpips"]), reverse=True)
    choisis, vus = [], set()
    for ligne in candidats:
        cle = (ligne["method"], int(ligne["index"]))
        if cle in vus:
            continue
        vus.add(cle)
        choisis.append({"method": ligne["method"], "index": int(ligne["index"]), "lpips": ligne["lpips"]})
        if len(choisis) == n:
            break
    return choisis


def changements(predictions, n):
    """Indices où le vote SR n'est pas celui de HR."""
    par_index = defaultdict(lambda: defaultdict(list))
    for ligne in predictions:
        par_index[int(ligne["index"])][ligne["condition"]].append(int(ligne["y_pred"]))
    scores = []
    for index, conds in par_index.items():
        if "hr" not in conds:
            continue
        vote_hr = vote(conds["hr"])
        desaccord = 0
        for cond in ("A0", "A"):
            if cond not in conds:
                continue
            if vote(conds[cond]) != vote_hr:
                desaccord += sum(int(p != vote_hr) for p in conds[cond])
        if desaccord > 0:
            scores.append((desaccord, index))
    scores.sort(reverse=True)
    return [index for _score, index in scores[:n]]


def vers_hwc(image):
    """CHW vers HWC."""
    return image.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def afficher_rangee(axes, images, titre):
    """Remplit une ligne de la figure."""
    for axe, image in zip(axes, images):
        if image is None:
            axe.axis("off")
            continue
        axe.imshow(np.clip(image, 0, 1))
        axe.set_xticks([])
        axe.set_yticks([])
    axes[0].set_ylabel(titre, fontsize=7)


def main():
    cfg = lire_yaml("configs/figures.yaml")
    eval_cfg = lire_yaml("configs/eval.yaml")
    n = int(cfg["n_failures"])
    lpips_lignes = lire_csv("results/per_image.csv")
    pred_lignes = lire_csv("results/predictions.csv")
    pires = pires_lpips(lpips_lignes, n)
    changes = changements(pred_lignes, n)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jeu = DermaSRDataset("test", "bicubic", config_path=eval_cfg["data_config"])
    modeles = {
        nom: charger_generateur(lire_yaml(eval_cfg["configs"][nom]), eval_cfg["checkpoints"][nom], device)
        for nom in ("A0", "A")
    }
    taille = int(lire_yaml(eval_cfg["data_config"])["size_hr"])

    def rendu(index, methode):
        basse, haute, _y = jeu[index]
        basse = basse.to(device)
        haute = haute.to(device)
        with torch.no_grad():
            if methode == "hr":
                image = haute
            elif methode == "bicubic":
                image = F.interpolate(
                    basse.unsqueeze(0), size=(taille, taille), mode="bicubic",
                    align_corners=False, antialias=True,
                ).squeeze(0)
            else:
                image = modeles[methode](basse.unsqueeze(0)).squeeze(0)
        return vers_hwc(image)

    fig, axes = plt.subplots(2, n, figsize=(2.4 * n, 5.2))
    for col, cas in enumerate(pires):
        afficher_rangee(
            [axes[0, col]],
            [rendu(cas["index"], cas["method"])],
            "",
        )
        axes[0, col].set_title(
            f"{cas['method']} #{cas['index']}\nLPIPS {cas['lpips']}", fontsize=8,
        )
    if not changes:
        for col in range(n):
            axes[1, col].axis("off")
        axes[1, 0].text(0.0, 0.5, "aucun changement de vote SR / HR", fontsize=9)
    else:
        for col in range(n):
            if col >= len(changes):
                axes[1, col].axis("off")
                continue
            index = changes[col]
            axes[1, col].imshow(np.clip(rendu(index, "A"), 0, 1))
            axes[1, col].set_title(f"changement #{index}", fontsize=8)
            axes[1, col].set_xticks([])
            axes[1, col].set_yticks([])
    titre = "Haut : 4 pires LPIPS (A0 ou A). Bas : changements de classe SR / HR."
    label = etiquette_budget(Path(__file__).resolve().parents[1])
    if label:
        titre = f"{label} — {titre}"
    fig.suptitle(titre, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    sortie = Path(cfg["failures"])
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=120)
    plt.close(fig)
    print(f"écrit {sortie}  changements={len(changes)}")


if __name__ == "__main__":
    main()
