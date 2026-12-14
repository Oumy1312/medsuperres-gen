"""Entraînement A0 (L1) ou A (L1 + LSGAN).

Même générateur, même budget, mêmes partitions. Le test n'est jamais lu.
Le checkpoint retenu est celui du meilleur PSNR de validation.
Reprise : python train.py --config configs/A.yaml --resume checkpoints/A/last.pt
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
from torch.utils.data import DataLoader

from models.discriminator import PatchGAN
from models.generator import SRResNet
from models.losses import perte_l1, perte_lsgan_discriminateur, perte_lsgan_generateur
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
    """Vérifie le protocole autorisé : A0 ou A, bicubique, sélection sur val."""
    experience = cfg["experiment"]
    perte = cfg["loss"]["name"]
    if experience == "A0" and perte != "l1":
        raise SystemExit("A0 n'utilise que la perte L1.")
    if experience == "A" and perte != "l1_adv":
        raise SystemExit("A utilise la perte L1 + adversariale.")
    if experience not in ("A0", "A"):
        raise SystemExit(f"expérience inconnue : {experience}")
    if experience == "A" and cfg["loss"].get("adversarial") != "lsgan":
        raise SystemExit("Le mode A attend adversarial: lsgan.")
    if cfg["data"]["mode"] != "bicubic":
        raise SystemExit("Seule la dégradation bicubique est utilisée.")
    if cfg["optim"]["name"] != "adam":
        raise SystemExit("Optimiseur prévu : adam.")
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
    """PSNR de chaque image du batch."""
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


def construire_payload(modele, optimiseur, scaler, etape, meilleur, gpu_secondes, device, generateur, extra=None):
    """Contenu commun de last.pt et best.pt. `extra` porte le discriminateur en mode A."""
    payload = {
        "step": etape,
        "generator": modele.state_dict(),
        "optimizer": optimiseur.state_dict(),
        "scaler": scaler.state_dict(),
        "best_val_psnr": meilleur,
        "gpu_seconds": gpu_secondes,
        "rng": etat_rng(device),
        "loader_rng": generateur.get_state(),
    }
    if extra:
        payload.update(extra)
    return payload


def ecrire_log(chemin, journal):
    """Réécrit log.json en entier."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    temporaire = chemin.with_suffix(".tmp")
    temporaire.write_text(json.dumps(journal, indent=2), encoding="utf-8")
    temporaire.replace(chemin)


def lire_log(chemin):
    """Relit un journal de reprise, ou None."""
    if not chemin.exists():
        return None
    return json.loads(chemin.read_text(encoding="utf-8"))


def temps_gpu(debut, fin):
    """Secondes GPU entre deux événements CUDA."""
    fin.synchronize()
    return debut.elapsed_time(fin) / 1000.0


def preparer_reprise(chemin, modele, optimiseur, scaler, device, discriminateur, optimiseur_d, scaler_d):
    """Charge un checkpoint. Renvoie (étape, meilleur PSNR, secondes GPU)."""
    etat = torch.load(chemin, map_location=device, weights_only=False)
    modele.load_state_dict(etat["generator"])
    optimiseur.load_state_dict(etat["optimizer"])
    scaler.load_state_dict(etat["scaler"])
    if discriminateur is not None:
        discriminateur.load_state_dict(etat["discriminator"])
        optimiseur_d.load_state_dict(etat["optimizer_d"])
        scaler_d.load_state_dict(etat["scaler_d"])
    restaurer_rng(etat["rng"], device)
    return int(etat["step"]), etat["best_val_psnr"], float(etat["gpu_seconds"])


def lots_apres_reprise(loader, generateur, graine, etape):
    """Repositionne le chargement dans l'époque en cours."""
    n_lots = len(loader)
    epoque = etape // n_lots
    reste = etape % n_lots
    generateur.manual_seed(int(graine) + epoque)
    lots = iter(loader)
    avancer_loader(lots, reste)
    return lots


def avancer_loader(iterateur, n_lots):
    """Saute les lots déjà consommés."""
    for _ in range(n_lots):
        next(iterateur)


def lot_suivant(loader, lots):
    """Passe à l'époque suivante quand l'itérateur est épuisé."""
    try:
        return next(lots), lots
    except StopIteration:
        lots = iter(loader)
        return next(lots), lots


def creer_optimiseur(parametres, cfg):
    """Adam avec les hyperparamètres du YAML, communs à A0 et A."""
    return torch.optim.Adam(
        parametres,
        lr=float(cfg["optim"]["lr"]),
        betas=tuple(float(b) for b in cfg["optim"]["betas"]),
        weight_decay=float(cfg["optim"]["weight_decay"]),
    )


def pas_a0(modele, optimiseur, scaler, perte, basse, haute, device, autocast_ok):
    """Un pas L1. Renvoie la perte détachée."""
    optimiseur.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, enabled=autocast_ok):
        sortie = modele(basse)
        if sortie.shape != haute.shape:
            raise SystemExit(f"forme SR {tuple(sortie.shape)} != HR {tuple(haute.shape)}")
        valeur = perte(sortie, haute)
    scaler.scale(valeur).backward()
    scaler.step(optimiseur)
    scaler.update()
    return {"l1": float(valeur.detach().cpu())}


def pas_a(modele, discriminateur, opt_g, opt_d, scaler_g, scaler_d, perte, basse, haute, device, cfg, autocast_ok):
    """Un pas LSGAN puis un pas générateur. Renvoie les pertes détachées."""
    lamb = float(cfg["loss"]["lambda_adv"])
    opt_d.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, enabled=autocast_ok):
        faux = modele(basse).detach()
        perte_d = perte_lsgan_discriminateur(discriminateur(haute), discriminateur(faux))
    scaler_d.scale(perte_d).backward()
    scaler_d.step(opt_d)
    scaler_d.update()

    opt_g.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, enabled=autocast_ok):
        sortie = modele(basse)
        if sortie.shape != haute.shape:
            raise SystemExit(f"forme SR {tuple(sortie.shape)} != HR {tuple(haute.shape)}")
        l1 = perte(sortie, haute)
        adv = perte_lsgan_generateur(discriminateur(sortie))
        total = l1 + lamb * adv
    scaler_g.scale(total).backward()
    scaler_g.step(opt_g)
    scaler_g.update()
    return {
        "l1": float(l1.detach().cpu()),
        "adv": float(adv.detach().cpu()),
        "loss_g": float(total.detach().cpu()),
        "loss_d": float(perte_d.detach().cpu()),
    }


def entrainer(cfg, iterations, reprise, dossier_force, sauter_val):
    """Boucle A0 ou A. `iterations` peut être raccourci par le smoke test."""
    verifier_config(cfg)
    fixer_graine(int(cfg["seed"]))
    preparer_runtime(cfg)
    device = choisir_device()
    autocast_ok = bool(cfg["amp"]["enabled"]) and device.type == "cuda"
    mode_a = cfg["experiment"] == "A"

    dossier = Path(dossier_force or cfg["paths"]["checkpoint_dir"])
    dossier.mkdir(parents=True, exist_ok=True)
    chemin_log = dossier / cfg["paths"]["log_name"]
    chemin_last = dossier / "last.pt"
    chemin_best = dossier / "best.pt"

    modele = SRResNet(cfg).to(device)
    optimiseur = creer_optimiseur(modele.parameters(), cfg)
    perte = perte_l1()
    scaler = torch.amp.GradScaler(device.type, enabled=autocast_ok)
    discriminateur = PatchGAN(cfg).to(device) if mode_a else None
    optimiseur_d = creer_optimiseur(discriminateur.parameters(), cfg) if mode_a else None
    scaler_d = torch.amp.GradScaler(device.type, enabled=autocast_ok) if mode_a else None

    loader_train, generateur = faire_loader("train", cfg, melanger=True)
    loader_val, _ = faire_loader("val", cfg, melanger=False)
    etape = 0
    meilleur = None
    gpu_secondes = 0.0
    if reprise:
        etape, meilleur, gpu_secondes = preparer_reprise(
            reprise, modele, optimiseur, scaler, device,
            discriminateur, optimiseur_d, scaler_d,
        )
        print(f"reprise à l'itération {etape}, gpu_seconds={gpu_secondes:.1f}")
    elif chemin_last.exists():
        print(f"Checkpoint déjà présent ({chemin_last}). Départ à zéro.")
        print(f"Pour reprendre : --resume {chemin_last}")
    lots = lots_apres_reprise(loader_train, generateur, cfg["seed"], etape)

    journal = lire_log(chemin_log) if reprise else None
    if journal is None:
        journal = {
            "experiment": cfg["experiment"],
            "seed": int(cfg["seed"]),
            "device": device.type,
            "amp": autocast_ok,
            "iterations_cible": int(iterations),
            "gpu_seconds": gpu_secondes,
            "wall_seconds": 0.0,
            "history": [],
        }
    journal["iterations_cible"] = int(iterations)
    print(f"{cfg['experiment']} sur {device.type}, amp={autocast_ok}, itérations {etape} -> {iterations}")

    modele.train()
    if discriminateur is not None:
        discriminateur.train()
    horloge_checkpoint = time.perf_counter()
    debut_run = time.perf_counter()
    intervalle = float(cfg["train"]["checkpoint_minutes"]) * 60.0
    mesurer_gpu = device.type == "cuda"

    while etape < int(iterations):
        lot, lots = lot_suivant(loader_train, lots)
        basse, haute, _etiquette = lot
        basse = basse.to(device, non_blocking=True)
        haute = haute.to(device, non_blocking=True)
        if mesurer_gpu:
            debut = torch.cuda.Event(enable_timing=True)
            fin = torch.cuda.Event(enable_timing=True)
            debut.record()
        t0 = time.perf_counter()
        if mode_a:
            mesures = pas_a(
                modele, discriminateur, optimiseur, optimiseur_d,
                scaler, scaler_d, perte, basse, haute, device, cfg, autocast_ok,
            )
        else:
            mesures = pas_a0(modele, optimiseur, scaler, perte, basse, haute, device, autocast_ok)
        duree_pas = time.perf_counter() - t0
        if mesurer_gpu:
            fin.record()
            gpu_secondes += temps_gpu(debut, fin)

        etape += 1
        ligne = {"step": etape, "gpu_seconds": gpu_secondes, "step_seconds": duree_pas}
        ligne.update(mesures)
        fin_de_run = etape >= int(iterations)
        pas_val = (not sauter_val) and (
            etape % int(cfg["train"]["val_every_steps"]) == 0 or fin_de_run
        )
        if pas_val:
            if discriminateur is not None:
                discriminateur.eval()
            psnr, ssim = evaluer_val(modele, loader_val, device, cfg, autocast_ok)
            if discriminateur is not None:
                discriminateur.train()
            ligne["val_psnr"] = psnr
            ligne["val_ssim"] = ssim
            if meilleur is None or psnr > meilleur:
                meilleur = psnr
                extra = None
                if mode_a:
                    extra = {
                        "discriminator": discriminateur.state_dict(),
                        "optimizer_d": optimiseur_d.state_dict(),
                        "scaler_d": scaler_d.state_dict(),
                    }
                sauver_checkpoint(
                    chemin_best,
                    construire_payload(
                        modele, optimiseur, scaler, etape, meilleur,
                        gpu_secondes, device, generateur, extra,
                    ),
                )
            ligne["best_val_psnr"] = meilleur
            print(f"step {etape}  {mesures}  val PSNR {psnr:.3f}  val SSIM {ssim:.4f}")
        elif etape % int(cfg["train"]["log_every_steps"]) == 0:
            print(f"step {etape}  {mesures}  gpu {gpu_secondes:.1f}s")

        journal["wall_seconds"] = float(journal.get("wall_seconds", 0.0)) + (time.perf_counter() - debut_run)
        debut_run = time.perf_counter()
        journal["gpu_seconds"] = gpu_secondes
        journal["best_val_psnr"] = meilleur
        journal["history"].append(ligne)
        if pas_val or etape % int(cfg["train"]["log_every_steps"]) == 0 or fin_de_run:
            ecrire_log(chemin_log, journal)

        echeance = (time.perf_counter() - horloge_checkpoint) >= intervalle
        if echeance or fin_de_run:
            extra = None
            if mode_a:
                extra = {
                    "discriminator": discriminateur.state_dict(),
                    "optimizer_d": optimiseur_d.state_dict(),
                    "scaler_d": scaler_d.state_dict(),
                }
            sauver_checkpoint(
                chemin_last,
                construire_payload(
                    modele, optimiseur, scaler, etape, meilleur,
                    gpu_secondes, device, generateur, extra,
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
    analyseur.add_argument("--checkpoint-dir", default=None)
    analyseur.add_argument("--skip-val", action="store_true")
    return analyseur.parse_args()


def main():
    args = analyser_arguments()
    cfg = lire_yaml(args.config)
    iterations = int(cfg["train"]["iterations"] if args.iterations is None else args.iterations)
    reprise = args.resume if args.resume else cfg["train"]["resume"]
    entrainer(cfg, iterations, reprise, args.checkpoint_dir, args.skip_val)


if __name__ == "__main__":
    main()
