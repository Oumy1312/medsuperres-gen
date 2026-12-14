"""ResNet-18 sur les images HR du train. Trois graines. Sélection sur val.

Le déséquilibre est compensé par une perte pondérée :
w_c = N / (C * n_c), N et n_c comptés sur le train seulement.
Aucun poids ImageNet : entraînement depuis zéro.
Le test n'est pas lu. Après sélection, le réseau est gelé.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18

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


def poids_classes(etiquettes, n_classes):
    """w_c = N / (C * n_c) sur le train."""
    comptes = np.bincount(etiquettes, minlength=n_classes).astype(np.float64)
    total = float(comptes.sum())
    return total / (n_classes * np.maximum(comptes, 1.0)), comptes


def f1_macro(vrai, pred, n_classes):
    """F1 macro sur un lot d'étiquettes."""
    return float(f1_score(
        vrai, pred, average="macro", labels=list(range(n_classes)), zero_division=0,
    ))


def predire(modele, loader, device):
    """Étiquettes prédites, modèle en évaluation."""
    modele.eval()
    vrais, preds = [], []
    with torch.no_grad():
        for _basse, haute, etiquette in loader:
            haute = haute.to(device)
            logits = modele(haute)
            preds.append(logits.argmax(dim=1).cpu().numpy())
            vrais.append(etiquette.numpy())
    return np.concatenate(vrais), np.concatenate(preds)


def construire(n_classes):
    """ResNet-18 sans poids préentraînés."""
    modele = resnet18(weights=None)
    modele.fc = nn.Linear(modele.fc.in_features, n_classes)
    return modele


def entrainer_graine(cfg, graine, epoques, device):
    """Entraîne une graine et sauvegarde le meilleur F1 de validation, puis gèle."""
    dossier = Path(cfg["checkpoint_dir"]) / f"seed{graine}"
    chemin = dossier / "best.pt"
    if chemin.exists():
        etat = torch.load(chemin, map_location="cpu", weights_only=False)
        if int(etat.get("epochs_done", 0)) >= int(epoques) and etat.get("frozen"):
            print(f"graine {graine} déjà gelée")
            return

    torch.manual_seed(graine)
    np.random.seed(graine)
    n_classes = int(cfg["n_classes"])
    train = DermaSRDataset("train", cfg["mode"], config_path=cfg["data_config"])
    val = DermaSRDataset("val", cfg["mode"], config_path=cfg["data_config"])
    poids, comptes = poids_classes(train.labels.astype(int), n_classes)
    generateur = torch.Generator()
    generateur.manual_seed(graine)
    loader_train = DataLoader(
        train, batch_size=int(cfg["batch_size"]), shuffle=True,
        num_workers=int(cfg["num_workers"]), generator=generateur,
    )
    loader_val = DataLoader(val, batch_size=int(cfg["batch_size"]), shuffle=False)
    modele = construire(n_classes).to(device)
    critere = nn.CrossEntropyLoss(weight=torch.tensor(poids, dtype=torch.float32, device=device))
    optimiseur = torch.optim.Adam(modele.parameters(), lr=float(cfg["lr"]))
    meilleur = None
    meilleur_etat = None
    for epoque in range(1, int(epoques) + 1):
        modele.train()
        for _basse, haute, etiquette in loader_train:
            haute = haute.to(device)
            etiquette = etiquette.to(device).long()
            optimiseur.zero_grad(set_to_none=True)
            perte = critere(modele(haute), etiquette)
            perte.backward()
            optimiseur.step()
        vrai, pred = predire(modele, loader_val, device)
        score = f1_macro(vrai, pred, n_classes)
        print(f"graine {graine}  époque {epoque}  val F1 macro {score:.4f}")
        if meilleur is None or score > meilleur:
            meilleur = score
            meilleur_etat = {cle: valeur.detach().cpu() for cle, valeur in modele.state_dict().items()}
    modele.load_state_dict(meilleur_etat)
    for parametre in modele.parameters():
        parametre.requires_grad_(False)
    dossier.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": modele.state_dict(),
        "seed": int(graine),
        "epochs_done": int(epoques),
        "val_f1_macro": meilleur,
        "class_weights": poids.tolist(),
        "class_counts_train": comptes.tolist(),
        "weight_formula": "w_c = N / (C * n_c) sur le train uniquement",
        "frozen": True,
        "pretrained": False,
    }, chemin)
    print(f"gelé : {chemin}")


def main():
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument("--config", default="configs/classifier.yaml")
    analyseur.add_argument("--epochs", type=int, default=None)
    args = analyseur.parse_args()
    cfg = lire_yaml(args.config)
    epoques = int(cfg["epochs"] if args.epochs is None else args.epochs)
    device = choisir_device()
    for graine in cfg["seeds"]:
        entrainer_graine(cfg, int(graine), epoques, device)
    formule = {
        "formula": "w_c = N / (C * n_c) sur le train uniquement",
        "seeds": [int(g) for g in cfg["seeds"]],
        "epochs": epoques,
    }
    etat = torch.load(
        Path(cfg["checkpoint_dir"]) / f"seed{int(cfg['seeds'][0])}" / "best.pt",
        map_location="cpu", weights_only=False,
    )
    formule["class_weights"] = etat["class_weights"]
    formule["class_counts_train"] = etat["class_counts_train"]
    Path("results").mkdir(parents=True, exist_ok=True)
    Path("results/classifier_weights.json").write_text(
        json.dumps(formule, indent=2), encoding="utf-8",
    )


if __name__ == "__main__":
    main()
