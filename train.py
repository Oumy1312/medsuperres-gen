"""Entraînement A0 : SRResNet, perte L1 seule.

Piloté par configs/A0.yaml. Le test n'est jamais lu.
La précision mixte et le temps GPU ne sont actifs que sur CUDA.
Reprise : python train.py --config configs/A0.yaml --resume checkpoints/A0/last.pt
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from skimage.metrics import structural_similarity
from torch import nn
from torch.utils.data import DataLoader

from models.generator import SRResNet
from utils.dataset import DermaSRDataset


def lire_yaml(chemin):
    """Charge un fichier YAML."""
    with open(chemin, encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def fixer_graine(graine):
    """Fixe les graines Python, NumPy et PyTorch."""
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(graine)


def graine_worker(worker_id):
    """Graine indépendante pour chaque worker du DataLoader."""
    del worker_id
    graine = torch.initial_seed() % 2**32
    np.random.seed(graine)
    random.seed(graine)


def choisir_device():
    """CUDA si disponible, sinon CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def preparer_runtime(cfg):
    """CUDNN déterministe ou non, selon le YAML."""
    deterministe = bool(cfg["train"]["deterministic"])
    torch.backends.cudnn.deterministic = deterministe
    torch.backends.cudnn.benchmark = not deterministe


def verifier_config(cfg):
    """Refuse tout autre protocole que A0 / L1 / bicubique."""
    if cfg["experiment"] != "A0" or cfg["loss"]["name"] != "l1":
        raise SystemExit("Phase 1 : seul A0 avec la perte L1 est implémenté.")
    if cfg["data"]["mode"] != "bicubic":
        raise SystemExit("Phase 1 : seule la dégradation bicubique est utilisée.")
    if cfg["optim"]["name"] != "adam":
        raise SystemExit("Optimiseur non prévu dans cette phase : adam uniquement.")
    if cfg["train"]["select_metric"] != "psnr":
        raise SystemExit("La sélection du checkpoint se fait sur le PSNR de validation.")
    donnees = lire_yaml(cfg["data"]["config_path"])
    if int(donnees["scale"]) != int(cfg["model"]["scale"]):
        raise SystemExit("model.scale et configs/data.yaml scale doivent être égaux.")


def faire_loader(split, cfg, melanger):
    """DataLoader sur une partition officielle. Jamais le test."""
    if split == "test":
        raise SystemExit("Le test ne sert ni à entraîner ni à choisir un checkpoint.")
    jeu = DermaSRDataset(split, cfg["data"]["mode"], config_path=cfg["data"]["config_path"])
    generateur = torch.Generator()
    generateur.manual_seed(int(cfg["seed"]))
    loader = DataLoader(
        jeu,
        batch_size=int(cfg["data"]["batch_size"]),
        shuffle=melanger,
        num_workers=int(cfg["data"]["num_workers"]),
        drop_last=bool(cfg["data"]["drop_last"]) if melanger else False,
        generator=generateur if melanger else None,
        worker_init_fn=graine_worker if melanger else None,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, generateur


def psnr_par_image(prediction, cible, amplitude):
    """PSNR de chaque image du batch. `amplitude` est le max des données (1.0)."""
    erreur = (prediction - cible).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
    return 10.0 * torch.log10((amplitude ** 2) / erreur)


def ssim_image(prediction, cible, amplitude):
    """SSIM d'une image HWC dans [0, 1]."""
    return float(structural_similarity(
        cible, prediction, data_range=amplitude, channel_axis=2,
    ))


def evaluer_val(modele, loader, device, cfg, autocast_ok):
    """PSNR et SSIM moyens sur la validation, image par image."""
    modele.eval()
    amplitude = float(cfg["metrics"]["data_range"])
    psnr_valeurs = []
    ssim_valeurs = []
    with torch.no_grad():
        for lot in loader:
            basse, haute, _etiquette = lot
            basse = basse.to(device, non_blocking=True)
            haute = haute.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=autocast_ok):
                sortie = modele(basse)
            sortie = sortie.float().clamp(0.0, amplitude)
            haute = haute.float().clamp(0.0, amplitude)
            psnr_valeurs.extend(psnr_par_image(sortie, haute, amplitude).cpu().tolist())
            sortie_hwc = sortie.permute(0, 2, 3, 1).cpu().numpy()
            haute_hwc = haute.permute(0, 2, 3, 1).cpu().numpy()
            for pred, vrai in zip(sortie_hwc, haute_hwc):
                ssim_valeurs.append(ssim_image(pred, vrai, amplitude))
    modele.train()
    return float(np.mean(psnr_valeurs)), float(np.mean(ssim_valeurs))


def etat_rng(device):
    """État des générateurs, pour une reprise fidèle."""
    etat = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if device.type == "cuda":
        etat["cuda"] = torch.cuda.get_rng_state_all()
    return etat


def restaurer_rng(etat, device):
    """Restaure les générateurs sauvegardés."""
    torch.set_rng_state(etat["torch"])
    np.random.set_state(etat["numpy"])
    random.setstate(etat["python"])
    if device.type == "cuda" and etat.get("cuda") is not None:
        torch.cuda.set_rng_state_all(etat["cuda"])


def sauver_checkpoint(chemin, payload):
    """Écrit un checkpoint atomique."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    temporaire = chemin.with_suffix(".tmp")
    torch.save(payload, temporaire)
    temporaire.replace(chemin)


def construire_payload(modele, optimiseur, scaler, etape, meilleur, gpu_secondes, device, generateur):
    """Contenu commun de last.pt et best.pt."""
    return {
        "step": etape,
        "generator": modele.state_dict(),
        "optimizer": optimiseur.state_dict(),
        "scaler": scaler.state_dict(),
        "best_val_psnr": meilleur,
        "gpu_seconds": gpu_secondes,
        "rng": etat_rng(device),
        "loader_rng": generateur.get_state(),
    }


def ecrire_log(chemin, journal):
    """Réécrit log.json en entier."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    temporaire = chemin.with_suffix(".tmp")
    temporaire.write_text(json.dumps(journal, indent=2), encoding="utf-8")
    temporaire.replace(chemin)


def temps_gpu(debut, fin, actif):
    """Secondes GPU entre deux événements CUDA. 0 hors GPU."""
    if not actif:
        return 0.0
    fin.synchronize()
    return debut.elapsed_time(fin) / 1000.0


def preparer_reprise(chemin, modele, optimiseur, scaler, device):
    """Charge un checkpoint. Renvoie (étape déjà faite, meilleur PSNR, secondes GPU)."""
    etat = torch.load(chemin, map_location=device, weights_only=False)
    modele.load_state_dict(etat["generator"])
    optimiseur.load_state_dict(etat["optimizer"])
    scaler.load_state_dict(etat["scaler"])
    restaurer_rng(etat["rng"], device)
    return int(etat["step"]), etat["best_val_psnr"], float(etat["gpu_seconds"])


def lots_apres_reprise(loader, generateur, graine, etape):
    """Repositionne le chargement au lot suivant, sans rejouer tout l'historique.

    Chaque époque est mélangée avec la graine `graine + numéro d'époque`.
    On ne saute que les lots déjà vus dans l'époque en cours.
    """
    n_lots = len(loader)
    epoque = etape // n_lots
    reste = etape % n_lots
    generateur.manual_seed(int(graine) + epoque)
    lots = iter(loader)
    avancer_loader(lots, reste)
    return lots


def avancer_loader(iterateur, n_lots):
    """Saute les lots déjà consommés pour retomber au bon endroit du cycle."""
    for _ in range(n_lots):
        next(iterateur)


def entrainer(cfg, iterations, reprise):
    """Boucle A0. `iterations` peut être raccourci par le smoke test."""
    verifier_config(cfg)
    fixer_graine(int(cfg["seed"]))
    preparer_runtime(cfg)
    device = choisir_device()
    autocast_ok = bool(cfg["amp"]["enabled"]) and device.type == "cuda"

    dossier = Path(cfg["paths"]["checkpoint_dir"])
    dossier.mkdir(parents=True, exist_ok=True)
    chemin_log = dossier / cfg["paths"]["log_name"]
    chemin_last = dossier / "last.pt"
    chemin_best = dossier / "best.pt"

    modele = SRResNet(cfg).to(device)
    optimiseur = torch.optim.Adam(
        modele.parameters(),
        lr=float(cfg["optim"]["lr"]),
        betas=tuple(float(b) for b in cfg["optim"]["betas"]),
        weight_decay=float(cfg["optim"]["weight_decay"]),
    )
    perte_l1 = nn.L1Loss()
    scaler = torch.amp.GradScaler(device.type, enabled=autocast_ok)

    loader_train, generateur = faire_loader("train", cfg, melanger=True)
    loader_val, _ = faire_loader("val", cfg, melanger=False)
    etape = 0
    meilleur = None
    gpu_secondes = 0.0
    if reprise:
        etape, meilleur, gpu_secondes = preparer_reprise(
            reprise, modele, optimiseur, scaler, device,
        )
        print(f"reprise à l'itération {etape}, gpu_seconds={gpu_secondes:.1f}")
    elif chemin_last.exists():
        print(f"Checkpoint déjà présent ({chemin_last}). Départ à zéro.")
        print(f"Pour reprendre : --resume {chemin_last}")
    lots = lots_apres_reprise(loader_train, generateur, cfg["seed"], etape)

    journal = {
        "experiment": cfg["experiment"],
        "seed": int(cfg["seed"]),
        "device": device.type,
        "amp": autocast_ok,
        "iterations_cible": int(iterations),
        "gpu_seconds": gpu_secondes,
        "history": [],
    }
    print(f"A0 sur {device.type}, amp={autocast_ok}, itérations {etape} -> {iterations}")

    modele.train()
    horloge_checkpoint = time.perf_counter()
    intervalle = float(cfg["train"]["checkpoint_minutes"]) * 60.0
    mesurer_gpu = device.type == "cuda"

    while etape < int(iterations):
        basse, haute, _etiquette = next(lots)
        basse = basse.to(device, non_blocking=True)
        haute = haute.to(device, non_blocking=True)

        if mesurer_gpu:
            debut = torch.cuda.Event(enable_timing=True)
            fin = torch.cuda.Event(enable_timing=True)
            debut.record()

        optimiseur.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=autocast_ok):
            sortie = modele(basse)
            if sortie.shape != haute.shape:
                raise SystemExit(f"forme SR {tuple(sortie.shape)} != HR {tuple(haute.shape)}")
            perte = perte_l1(sortie, haute)
        scaler.scale(perte).backward()
        scaler.step(optimiseur)
        scaler.update()

        if mesurer_gpu:
            fin.record()
            gpu_secondes += temps_gpu(debut, fin, True)

        etape += 1
        ligne = {"step": etape, "l1": float(perte.detach().cpu()), "gpu_seconds": gpu_secondes}

        fin_de_run = etape >= int(iterations)
        pas_val = etape % int(cfg["train"]["val_every_steps"]) == 0 or fin_de_run
        if pas_val:
            psnr, ssim = evaluer_val(modele, loader_val, device, cfg, autocast_ok)
            ligne["val_psnr"] = psnr
            ligne["val_ssim"] = ssim
            if meilleur is None or psnr > meilleur:
                meilleur = psnr
                sauver_checkpoint(
                    chemin_best,
                    construire_payload(
                        modele, optimiseur, scaler, etape, meilleur, gpu_secondes, device, generateur,
                    ),
                )
            ligne["best_val_psnr"] = meilleur
            print(f"step {etape}  L1 {ligne['l1']:.4f}  val PSNR {psnr:.3f}  val SSIM {ssim:.4f}")
        elif etape % int(cfg["train"]["log_every_steps"]) == 0:
            print(f"step {etape}  L1 {ligne['l1']:.4f}  gpu {gpu_secondes:.1f}s")

        if pas_val or etape % int(cfg["train"]["log_every_steps"]) == 0 or fin_de_run:
            journal["history"].append(ligne)
            journal["gpu_seconds"] = gpu_secondes
            journal["best_val_psnr"] = meilleur
            ecrire_log(chemin_log, journal)

        echeance = (time.perf_counter() - horloge_checkpoint) >= intervalle
        if echeance or fin_de_run:
            sauver_checkpoint(
                chemin_last,
                construire_payload(
                    modele, optimiseur, scaler, etape, meilleur, gpu_secondes, device, generateur,
                ),
            )
            horloge_checkpoint = time.perf_counter()
            print(f"checkpoint {chemin_last}  step {etape}  gpu {gpu_secondes:.1f}s")

    print(f"terminé. log : {chemin_log}")


def analyser_arguments():
    """Arguments de ligne de commande."""
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument("--config", required=True)
    analyseur.add_argument("--iterations", type=int, default=None)
    analyseur.add_argument("--resume", default=None)
    return analyseur.parse_args()


def main():
    args = analyser_arguments()
    cfg = lire_yaml(args.config)
    iterations = int(cfg["train"]["iterations"] if args.iterations is None else args.iterations)
    reprise = args.resume if args.resume else cfg["train"]["resume"]
    entrainer(cfg, iterations, reprise)


if __name__ == "__main__":
    main()
