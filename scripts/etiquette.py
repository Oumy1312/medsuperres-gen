"""Label de budget et comparaison A0 / A, lus dans les YAML et les log.json."""
import json
from pathlib import Path

import yaml

LABEL_REDUIT = "budget réduit (CPU)"


def lire_yaml(chemin):
    """Charge un fichier YAML."""
    with open(chemin, encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def _aplati(prefixe, valeur, sortie):
    """Aplatit un dictionnaire en clés pointées."""
    if isinstance(valeur, dict):
        for cle, sous in valeur.items():
            suivant = f"{prefixe}.{cle}" if prefixe else str(cle)
            _aplati(suivant, sous, sortie)
    else:
        sortie[prefixe] = valeur


def _hors_budget(cle):
    """Clés qui ont le droit de différer entre A0 et A."""
    return (
        cle == "experiment"
        or cle.startswith("paths.")
        or cle.startswith("loss.")
        or cle.startswith("discriminator.")
    )


def etiquette_budget(racine):
    """« budget réduit (CPU) » tant que les logs n'ont pas atteint iterations_complet.

    Chaîne vide si A0 et A ont tous les deux ce nombre d'itérations.
    TODO si un log ou un YAML manque.
    """
    racine = Path(racine)
    try:
        a0 = lire_yaml(racine / "configs" / "A0.yaml")
        autre = lire_yaml(racine / "configs" / "A.yaml")
    except OSError:
        return "TODO"
    complet_a0 = int(a0["train"]["iterations_complet"])
    complet_a = int(autre["train"]["iterations_complet"])
    if complet_a0 != complet_a:
        return LABEL_REDUIT
    for nom in ("A0", "A"):
        journal = racine / "checkpoints" / nom / "log.json"
        if not journal.exists():
            return "TODO"
        donnees = json.loads(journal.read_text(encoding="utf-8"))
        if int(donnees["iterations_cible"]) != complet_a0:
            return LABEL_REDUIT
    return ""


def comparaison_budget(racine):
    """Texte sur l'égalité du budget. Les écarts citent les valeurs des fichiers."""
    racine = Path(racine)
    a0 = lire_yaml(racine / "configs" / "A0.yaml")
    autre = lire_yaml(racine / "configs" / "A.yaml")
    plat_a0, plat_a = {}, {}
    _aplati("", a0, plat_a0)
    _aplati("", autre, plat_a)
    ecarts = []
    for cle in sorted(set(plat_a0) | set(plat_a)):
        if _hors_budget(cle):
            continue
        if plat_a0.get(cle) != plat_a.get(cle):
            ecarts.append(f"- {cle} : A0={plat_a0.get(cle)!r} A={plat_a.get(cle)!r}")
    for champ in ("seed", "iterations_cible"):
        valeurs = {}
        for nom in ("A0", "A"):
            journal = racine / "checkpoints" / nom / "log.json"
            if not journal.exists():
                ecarts.append(f"- log {nom} absent")
                continue
            donnees = json.loads(journal.read_text(encoding="utf-8"))
            valeurs[nom] = donnees.get(champ)
        if len(valeurs) == 2 and valeurs["A0"] != valeurs["A"]:
            ecarts.append(
                f"- log.json {champ} : A0={valeurs['A0']!r} A={valeurs['A']!r}"
            )
    if not ecarts:
        return (
            "Aucune différence de budget entre A0 et A "
            "(configs/A0.yaml, configs/A.yaml, checkpoints/A0/log.json, "
            "checkpoints/A/log.json) : graine, itérations cibles, batch et "
            "générateur identiques. Les temps mur ne sont pas un paramètre de "
            "budget ; ils sont dans results/timing.json."
        )
    return "Différences de budget entre A0 et A :\n" + "\n".join(ecarts)
