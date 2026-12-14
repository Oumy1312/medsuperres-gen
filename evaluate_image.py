"""PSNR, SSIM et LPIPS (alex) sur le test, pour bicubique, A0 et A.

Le checkpoint est best.pt, choisi sur la validation pendant l'entraînement.
Ce script ne sélectionne rien. Les chiffres écrits viennent uniquement des images.
"""
import csv
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from skimage.metrics import structural_similarity

from models.generator import charger_generateur
from utils.dataset import DermaSRDataset


def lire_yaml(chemin):
    """Charge un fichier YAML."""
    with open(chemin, encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def choisir_device():
    """CUDA si disponible, sinon CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def bicubique_haut(basse, taille):
    """Remonte le LR en bicubique. Référence sans modèle."""
    return F.interpolate(
        basse, size=(taille, taille), mode="bicubic", align_corners=False, antialias=True,
    ).clamp(0.0, 1.0)


def psnr_image(prediction, cible):
    """PSNR d'une image, données dans [0, 1]."""
    erreur = float(np.mean((prediction - cible) ** 2))
    if erreur <= 1e-10:
        return 100.0
    return float(10.0 * np.log10(1.0 / erreur))


def ssim_image(prediction, cible):
    """SSIM d'une image HWC."""
    return float(structural_similarity(cible, prediction, data_range=1.0, channel_axis=2))


def ecrire_csv(chemin, lignes, colonnes):
    """Écrit un CSV."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("w", encoding="utf-8", newline="") as fichier:
        auteur = csv.DictWriter(fichier, fieldnames=colonnes)
        auteur.writeheader()
        auteur.writerows(lignes)


def resumer(valeurs, ddof):
    """Moyenne et écart-type. ddof vient du YAML."""
    tableau = np.asarray(valeurs, dtype=np.float64)
    return float(tableau.mean()), float(tableau.std(ddof=int(ddof)))


def evaluer():
    """Parcourt le test et écrit les deux CSV."""
    cfg = lire_yaml("configs/eval.yaml")
    device = choisir_device()
    donnees = lire_yaml(cfg["data_config"])
    taille = int(donnees["size_hr"])
    jeu = DermaSRDataset("test", "bicubic", config_path=cfg["data_config"])
    loader = torch.utils.data.DataLoader(
        jeu, batch_size=int(cfg["batch_size"]), shuffle=False, num_workers=0,
    )
    modeles = {}
    for nom in cfg["methods"]:
        if nom == "bicubic":
            continue
        config_modele = lire_yaml(cfg["configs"][nom])
        chemin = Path(cfg["checkpoints"][nom])
        if not chemin.exists():
            raise SystemExit(f"checkpoint manquant : {chemin}")
        modeles[nom] = charger_generateur(config_modele, chemin, device)
    mesure_lpips = lpips.LPIPS(net=cfg["lpips_net"]).to(device)
    mesure_lpips.eval()

    lignes = []
    curseur = 0
    with torch.no_grad():
        for basse, haute, etiquettes in loader:
            basse = basse.to(device)
            haute = haute.to(device)
            haute_m = haute.clamp(0.0, 1.0)
            sorties = {"bicubic": bicubique_haut(basse, taille)}
            for nom, modele in modeles.items():
                sorties[nom] = modele(basse).clamp(0.0, 1.0)
            lot = basse.shape[0]
            for nom in cfg["methods"]:
                prediction = sorties[nom]
                distances = mesure_lpips(prediction * 2.0 - 1.0, haute_m * 2.0 - 1.0)
                pred_hwc = prediction.permute(0, 2, 3, 1).cpu().numpy()
                hr_hwc = haute_m.permute(0, 2, 3, 1).cpu().numpy()
                for i in range(lot):
                    lignes.append({
                        "index": curseur + i,
                        "label": int(etiquettes[i]),
                        "method": nom,
                        "psnr": psnr_image(pred_hwc[i], hr_hwc[i]),
                        "ssim": ssim_image(pred_hwc[i], hr_hwc[i]),
                        "lpips": float(distances[i].item()),
                    })
            curseur += lot

    colonnes = ["index", "label", "method", "psnr", "ssim", "lpips"]
    ecrire_csv(Path(cfg["output_per_image"]), lignes, colonnes)
    resume = []
    for nom in cfg["methods"]:
        sous = [ligne for ligne in lignes if ligne["method"] == nom]
        ligne = {"method": nom, "n": len(sous)}
        for cle in ("psnr", "ssim", "lpips"):
            moyenne, ecart = resumer([item[cle] for item in sous], cfg["std_ddof"])
            ligne[f"{cle}_mean"] = moyenne
            ligne[f"{cle}_std"] = ecart
        resume.append(ligne)
    colonnes_resume = ["method", "n", "psnr_mean", "psnr_std", "ssim_mean", "ssim_std", "lpips_mean", "lpips_std"]
    ecrire_csv(Path(cfg["output_summary"]), resume, colonnes_resume)
    print(f"écrit {cfg['output_summary']} et {cfg['output_per_image']}")


if __name__ == "__main__":
    evaluer()
