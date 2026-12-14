"""Classifieurs gelés sur bicubique, A0, A et HR, partition test.

F1 macro : moyenne et écart-type sur les 3 graines.
IC 95 % : bootstrap du test, graine fixée dans le YAML.
overlap vrai si l'IoU de deux intervalles dépasse overlap_iou_min.
Un overlap large interdit de conclure à un gain : le rapport ne le fait pas.
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score
from torchvision.models import resnet18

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


def charger_classifieur(chemin, n_classes, device):
    """Charge un ResNet gelé."""
    etat = torch.load(chemin, map_location=device, weights_only=False)
    modele = resnet18(weights=None)
    from torch import nn
    modele.fc = nn.Linear(modele.fc.in_features, n_classes)
    modele.load_state_dict(etat["model"])
    modele.to(device)
    modele.eval()
    for parametre in modele.parameters():
        parametre.requires_grad_(False)
    return modele, int(etat["seed"])


def bicubique_haut(basse, taille):
    """Référence bicubique, sans générateur."""
    return F.interpolate(
        basse, size=(taille, taille), mode="bicubic", align_corners=False, antialias=True,
    ).clamp(0.0, 1.0)


def f1_macro(vrai, pred, n_classes):
    """F1 macro."""
    return float(f1_score(
        vrai, pred, average="macro", labels=list(range(n_classes)), zero_division=0,
    ))


def iou_intervalles(a_bas, a_haut, b_bas, b_haut):
    """IoU de deux intervalles fermés."""
    inter = max(0.0, min(a_haut, b_haut) - max(a_bas, b_bas))
    union = max(a_haut, b_haut) - min(a_bas, b_bas)
    if union <= 0.0:
        return 1.0
    return inter / union


def bootstrap(vrai, predictions, n_classes, n_tirages, graine):
    """IC 95 % du F1 macro moyen sur les graines, par rééchantillonnage du test."""
    generateur = np.random.default_rng(graine)
    n = len(vrai)
    moyennes = []
    for _ in range(int(n_tirages)):
        choix = generateur.integers(0, n, size=n)
        scores = [f1_macro(vrai[choix], pred[choix], n_classes) for pred in predictions]
        moyennes.append(float(np.mean(scores)))
    bas, haut = np.percentile(moyennes, [2.5, 97.5])
    return float(bas), float(haut)


def image_condition(nom, basse, haute, modeles, taille):
    """Image 128 px de la condition demandée."""
    if nom == "hr":
        return haute.clamp(0.0, 1.0)
    if nom == "bicubic":
        return bicubique_haut(basse, taille)
    return modeles[nom](basse).clamp(0.0, 1.0)


def evaluer():
    """Écrit downstream.csv, downstream.json et predictions.csv."""
    cfg = lire_yaml("configs/downstream.yaml")
    eval_cfg = lire_yaml(cfg["eval_config"])
    class_cfg = lire_yaml(cfg["classifier_config"])
    donnees = lire_yaml(cfg["data_config"])
    device = choisir_device()
    taille = int(donnees["size_hr"])
    n_classes = int(class_cfg["n_classes"])
    jeu = DermaSRDataset("test", "bicubic", config_path=cfg["data_config"])
    loader = torch.utils.data.DataLoader(jeu, batch_size=int(cfg["batch_size"]), shuffle=False)

    modeles = {}
    for nom in ("A0", "A"):
        chemin = Path(eval_cfg["checkpoints"][nom])
        if not chemin.exists():
            raise SystemExit(f"checkpoint manquant : {chemin}")
        modeles[nom] = charger_generateur(lire_yaml(eval_cfg["configs"][nom]), chemin, device)

    classifieurs = []
    for graine in class_cfg["seeds"]:
        chemin = Path(class_cfg["checkpoint_dir"]) / f"seed{int(graine)}" / "best.pt"
        if not chemin.exists():
            raise SystemExit(f"classifieur manquant : {chemin}")
        classifieurs.append(charger_classifieur(chemin, n_classes, device))

    n = len(jeu)
    predictions = {
        cond: {seed: np.zeros(n, dtype=np.int64) for _modele, seed in classifieurs}
        for cond in cfg["conditions"]
    }
    vrais = np.zeros(n, dtype=np.int64)
    lignes_pred = []
    curseur = 0
    with torch.no_grad():
        for basse, haute, etiquettes in loader:
            basse = basse.to(device)
            haute = haute.to(device)
            lot = basse.shape[0]
            vrais[curseur:curseur + lot] = etiquettes.numpy()
            for cond in cfg["conditions"]:
                image = image_condition(cond, basse, haute, modeles, taille)
                for modele, graine in classifieurs:
                    pred = modele(image).argmax(dim=1).cpu().numpy()
                    predictions[cond][graine][curseur:curseur + lot] = pred
                    for i in range(lot):
                        lignes_pred.append({
                            "index": curseur + i,
                            "condition": cond,
                            "seed": int(graine),
                            "y_true": int(etiquettes[i]),
                            "y_pred": int(pred[i]),
                        })
            curseur += lot

    synthese = {}
    for cond in cfg["conditions"]:
        scores, rappels, precisions = [], [], []
        precisions_macro = []
        for _modele, graine in classifieurs:
            pred = predictions[cond][graine]
            scores.append(f1_macro(vrais, pred, n_classes))
            rappels.append(recall_score(
                vrais, pred, average=None, labels=list(range(n_classes)), zero_division=0,
            ))
            precisions.append(precision_score(
                vrais, pred, average=None, labels=list(range(n_classes)), zero_division=0,
            ))
            precisions_macro.append(float(precision_score(
                vrais, pred, average="macro", labels=list(range(n_classes)), zero_division=0,
            )))
        liste = [predictions[cond][graine] for _m, graine in classifieurs]
        bas, haut = bootstrap(
            vrais, liste, n_classes, cfg["bootstrap_samples"], cfg["bootstrap_seed"],
        )
        rappel_moyen = np.mean(np.stack(rappels), axis=0)
        precision_moyenne = np.mean(np.stack(precisions), axis=0)
        synthese[cond] = {
            "f1_macro_mean": float(np.mean(scores)),
            "f1_macro_std": float(np.std(scores, ddof=1)),
            "f1_macro_seeds": scores,
            "precision_macro_mean": float(np.mean(precisions_macro)),
            "precision_macro_std": float(np.std(precisions_macro, ddof=1)),
            "recall_per_class_mean": rappel_moyen.tolist(),
            "precision_per_class_mean": precision_moyenne.tolist(),
            "ci95_low": bas,
            "ci95_high": haut,
        }

    seuil = float(cfg["overlap_iou_min"])
    reference = synthese["hr"]
    bicubique = synthese["bicubic"]
    for cond, bloc in synthese.items():
        bloc["overlap_with_hr"] = iou_intervalles(
            bloc["ci95_low"], bloc["ci95_high"], reference["ci95_low"], reference["ci95_high"],
        ) >= seuil
        bloc["overlap_with_bicubic"] = iou_intervalles(
            bloc["ci95_low"], bloc["ci95_high"], bicubique["ci95_low"], bicubique["ci95_high"],
        ) >= seuil
        bloc["overlap_iou_min"] = seuil
        if cond == "hr":
            bloc["overlap_with_hr"] = False
        if cond == "bicubic":
            bloc["overlap_with_bicubic"] = False
        bloc["overlap"] = bool(bloc["overlap_with_hr"] or bloc["overlap_with_bicubic"])

    Path("results").mkdir(parents=True, exist_ok=True)
    Path(cfg["output_json"]).write_text(json.dumps(synthese, indent=2), encoding="utf-8")
    colonnes = [
        "condition", "f1_macro_mean", "f1_macro_std", "precision_macro_mean",
        "precision_macro_std", "ci95_low", "ci95_high", "overlap",
        "overlap_with_hr", "overlap_with_bicubic",
    ]
    for classe in range(n_classes):
        colonnes.append(f"recall_class_{classe}")
    lignes = []
    for cond, bloc in synthese.items():
        ligne = {cle: bloc[cle] for cle in colonnes if cle in bloc and not cle.startswith("recall_")}
        ligne["condition"] = cond
        for classe, valeur in enumerate(bloc["recall_per_class_mean"]):
            ligne[f"recall_class_{classe}"] = valeur
        lignes.append(ligne)
    with Path(cfg["output_csv"]).open("w", encoding="utf-8", newline="") as fichier:
        auteur = csv.DictWriter(fichier, fieldnames=colonnes)
        auteur.writeheader()
        auteur.writerows(lignes)
    with Path(cfg["output_predictions"]).open("w", encoding="utf-8", newline="") as fichier:
        auteur = csv.DictWriter(
            fichier, fieldnames=["index", "condition", "seed", "y_true", "y_pred"],
        )
        auteur.writeheader()
        auteur.writerows(lignes_pred)
    print(f"écrit {cfg['output_csv']}")


if __name__ == "__main__":
    evaluer()
