"""Écrit report/faits_chiffres.md depuis results/. Pas d'interprétation.

Les phrases de recouvrement utilisent seulement le champ overlap
(et overlap_with_hr, overlap_with_bicubic) du CSV aval.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from etiquette import etiquette_budget

RACINE = Path(__file__).resolve().parents[1]


def lire_csv(chemin):
    """Lignes d'un CSV, texte exact des cellules."""
    with chemin.open(encoding="utf-8", newline="") as fichier:
        return list(csv.DictReader(fichier))


def est_vrai(valeur):
    """Booléen tel qu'écrit dans le CSV."""
    return str(valeur).strip().lower() == "true"


def phrase(nom, autre, champ, ligne, autre_ligne):
    """Une phrase factuelle. Le verbe dépend du champ overlap cité."""
    mot = "se recouvrent" if est_vrai(ligne[champ]) else "ne se recouvrent pas"
    return (
        f"Le F1 macro de {nom} est {ligne['f1_macro_mean']} "
        f"[IC {ligne['ci95_low']}–{ligne['ci95_high']}], "
        f"celui de {autre} est {autre_ligne['f1_macro_mean']} "
        f"[IC {autre_ligne['ci95_low']}–{autre_ligne['ci95_high']}] ; "
        f"les intervalles {mot} "
        f"(champ {champ} = {ligne[champ]}, source : results/downstream.csv)."
    )


def main():
    """Assemble le fichier de faits."""
    label = etiquette_budget(RACINE)
    image = lire_csv(RACINE / "results" / "image_metrics.csv")
    aval = {
        ligne["condition"]: ligne
        for ligne in lire_csv(RACINE / "results" / "downstream.csv")
    }
    morceaux = ["# Faits et chiffres", ""]
    if label:
        morceaux.append(label)
        morceaux.append("")
    morceaux.append("Valeurs copiées depuis les fichiers cités. Pas d'interprétation.")
    morceaux.append("")
    morceaux.append("## Métriques image")
    morceaux.append("")
    morceaux.append("Source : results/image_metrics.csv")
    morceaux.append("")
    for ligne in image:
        morceaux.append(f"### {ligne['method']}")
        morceaux.append("")
        for cle in (
            "n", "psnr_mean", "psnr_std", "ssim_mean", "ssim_std",
            "lpips_mean", "lpips_std",
        ):
            morceaux.append(f"- {cle} : {ligne[cle]} (results/image_metrics.csv)")
        morceaux.append("")
    morceaux.append("## Évaluation aval")
    morceaux.append("")
    morceaux.append("Source : results/downstream.csv")
    morceaux.append("")
    for condition, ligne in aval.items():
        morceaux.append(f"### {condition}")
        morceaux.append("")
        for cle, valeur in ligne.items():
            if cle == "condition":
                continue
            morceaux.append(f"- {cle} : {valeur} (results/downstream.csv)")
        morceaux.append("")
    morceaux.append("## Phrases lues sur le champ overlap")
    morceaux.append("")
    morceaux.append(
        "Le F1 macro de A est "
        f"{aval['A']['f1_macro_mean']} "
        f"[IC {aval['A']['ci95_low']}–{aval['A']['ci95_high']}], "
        "celui de A0 est "
        f"{aval['A0']['f1_macro_mean']} "
        f"[IC {aval['A0']['ci95_low']}–{aval['A0']['ci95_high']}] "
        f"(source : results/downstream.csv). "
        f"Le champ overlap de A vaut {aval['A']['overlap']} ; "
        f"le champ overlap de A0 vaut {aval['A0']['overlap']}."
    )
    morceaux.append("")
    paires = (
        ("bicubic", "hr", "overlap_with_hr"),
        ("A0", "hr", "overlap_with_hr"),
        ("A", "hr", "overlap_with_hr"),
        ("A0", "bicubic", "overlap_with_bicubic"),
        ("A", "bicubic", "overlap_with_bicubic"),
        ("hr", "bicubic", "overlap_with_bicubic"),
    )
    for nom, autre, champ in paires:
        morceaux.append(phrase(nom, autre, champ, aval[nom], aval[autre]))
        morceaux.append("")
    morceaux.append(
        "Le champ overlap est l'union de overlap_with_hr et de "
        "overlap_with_bicubic. S'il vaut True, ne pas conclure à un gain."
    )
    morceaux.append("")
    morceaux.append("## Temps")
    morceaux.append("")
    chemin_temps = RACINE / "results" / "timing.json"
    if chemin_temps.exists():
        morceaux.append("Source : results/timing.json")
        morceaux.append("")
        morceaux.append("```")
        morceaux.append(chemin_temps.read_text(encoding="utf-8").rstrip())
        morceaux.append("```")
    else:
        morceaux.append("TODO")
    sortie = RACINE / "report" / "faits_chiffres.md"
    sortie.write_text("\n".join(morceaux) + "\n", encoding="utf-8")
    print(f"écrit {sortie}")


if __name__ == "__main__":
    main()
