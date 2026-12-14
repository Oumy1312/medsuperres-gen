"""Enchaîne A0, A, les évaluations et les figures. Reprend si un checkpoint existe.

python scripts/run_pipeline.py --budget cpu_reduit
python scripts/run_pipeline.py --budget complet

cpu_reduit et complet sont lus dans les YAML. La valeur retenue est écrite
dans la clé iterations, identique pour A0 et A.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

RACINE = Path(__file__).resolve().parents[1]
try:
    sys.stdout.reconfigure(line_buffering=True)
except (AttributeError, OSError):
    pass


def lire_yaml(chemin):
    """Charge un fichier YAML."""
    with open(chemin, encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def ecrire_cle(chemin, motif, valeur):
    """Remplace la première clé active, sans toucher aux variantes _complet."""
    texte = Path(chemin).read_text(encoding="utf-8")
    nouveau, n = re.subn(motif, valeur, texte, count=1, flags=re.M)
    if n != 1:
        raise SystemExit(f"clé introuvable dans {chemin}")
    Path(chemin).write_text(nouveau, encoding="utf-8")


def fixer_budget_sr(nom):
    """Recopie le même nombre d'itérations dans A0.yaml et A.yaml."""
    cle = f"iterations_{nom}"
    valeurs = []
    for config in ("configs/A0.yaml", "configs/A.yaml"):
        cfg = lire_yaml(RACINE / config)
        valeurs.append(int(cfg["train"][cle]))
    if valeurs[0] != valeurs[1]:
        raise SystemExit(f"budget {cle} différent entre A0 ({valeurs[0]}) et A ({valeurs[1]})")
    for config in ("configs/A0.yaml", "configs/A.yaml"):
        ecrire_cle(RACINE / config, r"^  iterations: \d+", f"  iterations: {valeurs[0]}")
    return valeurs[0]


def fixer_budget_classifieur(nom):
    """Recopie le nombre d'époques du budget choisi."""
    cfg = lire_yaml(RACINE / "configs/classifier.yaml")
    epoques = int(cfg[f"epochs_{nom}"])
    ecrire_cle(RACINE / "configs/classifier.yaml", r"^epochs: \d+", f"epochs: {epoques}")
    return epoques


def lancer(args):
    """Sous-processus, arrêt si le code de retour n'est pas nul."""
    print(" ", " ".join(args), flush=True)
    subprocess.run(args, cwd=RACINE, check=True)


def mesurer(config, dossier):
    """Trois pas sans validation, pour estimer la durée avant le vrai run."""
    shutil.rmtree(RACINE / dossier, ignore_errors=True)
    lancer([
        sys.executable, "train.py",
        "--config", config,
        "--iterations", "3",
        "--skip-val",
        "--checkpoint-dir", dossier,
    ])
    journal = json.loads((RACINE / dossier / "log.json").read_text(encoding="utf-8"))
    durees = [float(ligne["step_seconds"]) for ligne in journal["history"]]
    shutil.rmtree(RACINE / dossier, ignore_errors=True)
    return sum(durees) / len(durees)


def deja_fini(dossier, cible):
    """True si last.pt a déjà atteint le nombre d'itérations."""
    chemin = RACINE / dossier / "last.pt"
    if not chemin.exists():
        return False, None
    import torch
    etat = torch.load(chemin, map_location="cpu", weights_only=False)
    return int(etat["step"]) >= int(cible), str(chemin)


def entrainer(config, dossier, cible):
    """Lance ou reprend un entraînement."""
    fini, chemin = deja_fini(dossier, cible)
    if fini:
        print(f"déjà terminé : {dossier} ({cible} itérations)")
        return
    commande = [sys.executable, "train.py", "--config", config]
    if chemin:
        commande += ["--resume", chemin]
    lancer(commande)


def ecrire_timing():
    """Copie les temps lus dans les log.json vers results/timing.json."""
    contenu = {}
    for nom in ("A0", "A"):
        source = f"checkpoints/{nom}/log.json"
        journal = json.loads((RACINE / source).read_text(encoding="utf-8"))
        contenu[nom] = {
            "gpu_seconds": journal["gpu_seconds"],
            "wall_seconds": journal["wall_seconds"],
            "iterations_cible": journal["iterations_cible"],
            "device": journal["device"],
            "source": source,
        }
    chemin = RACINE / "results" / "timing.json"
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(contenu, indent=2), encoding="utf-8")
    print(f"écrit {chemin}", flush=True)


def main():
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument("--budget", required=True, choices=["cpu_reduit", "complet"])
    args = analyseur.parse_args()
    iterations = fixer_budget_sr(args.budget)
    epoques = fixer_budget_classifieur(args.budget)
    print(
        f"budget {args.budget} : {iterations} itérations A0 et A, {epoques} époque(s) classifieur",
        flush=True,
    )
    duree_a0 = mesurer("configs/A0.yaml", "checkpoints/_probe_a0")
    duree_a = mesurer("configs/A.yaml", "checkpoints/_probe_a")
    estime = (duree_a0 + duree_a) * iterations
    print(f"mesure A0 : {duree_a0:.3f} s/itération (3 pas, hors validation)", flush=True)
    print(f"mesure A : {duree_a:.3f} s/itération (3 pas, hors validation)", flush=True)
    print(
        f"durée estimée A0+A : {estime / 60.0:.1f} min, hors validations finales",
        flush=True,
    )
    entrainer("configs/A0.yaml", "checkpoints/A0", iterations)
    entrainer("configs/A.yaml", "checkpoints/A", iterations)
    lancer([sys.executable, "evaluate_image.py"])
    lancer([sys.executable, "classifier/train_classifier.py"])
    lancer([sys.executable, "evaluate_downstream.py"])
    ecrire_timing()
    lancer([sys.executable, "scripts/rebuild_report.py"])


if __name__ == "__main__":
    main()
