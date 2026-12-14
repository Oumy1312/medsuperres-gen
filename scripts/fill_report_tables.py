"""Insère dans le rapport les tableaux lus dans results/. Pas d'interprétation."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from etiquette import etiquette_budget


def tableau(titre, chemin):
    """Tableau LaTeX dont les cellules sont le texte exact du CSV."""
    if not chemin.exists():
        return f"\\paragraph{{{titre}}} TODO : fichier absent ({chemin.as_posix()}).\n"
    with chemin.open(encoding="utf-8", newline="") as fichier:
        lignes = list(csv.reader(fichier))
    if not lignes:
        return f"\\paragraph{{{titre}}} TODO : fichier vide ({chemin.as_posix()}).\n"
    entete, corps = lignes[0], lignes[1:]

    def cellule(valeur):
        return valeur.replace("_", r"\_")

    tete = " & ".join(cellule(c) for c in entete) + r" \\"
    rangees = "\n".join(" & ".join(cellule(c) for c in ligne) + r" \\" for ligne in corps)
    spec = "l" * len(entete)
    return (
        f"\\paragraph{{{titre}}}\n"
        "\\begin{tiny}\\begin{tabular}{" + spec + "}\n\\hline\n"
        + tete + "\n\\hline\n" + rangees + "\n\\hline\n\\end{tabular}\\end{tiny}\n"
    )


def main():
    racine = Path(__file__).resolve().parents[1]
    morceaux = [
        tableau("Métriques image (test)", racine / "results" / "image_metrics.csv"),
        tableau("Évaluation aval (test)", racine / "results" / "downstream.csv"),
    ]
    label = etiquette_budget(racine)
    if label:
        morceaux.insert(0, f"\\paragraph{{Budget}} {label}\n")
    timing = racine / "results" / "timing.json"
    if timing.exists():
        morceaux.append(
            "\\paragraph{Temps}\n\\begin{verbatim}\n"
            + timing.read_text(encoding="utf-8")
            + "\\end{verbatim}\n"
        )
    else:
        morceaux.append("\\paragraph{Temps} TODO : results/timing.json absent.\n")
    sortie = racine / "report" / "results_tables.tex"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text("".join(morceaux), encoding="utf-8")
    print(f"écrit {sortie}")


if __name__ == "__main__":
    main()
