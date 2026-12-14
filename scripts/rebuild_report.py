"""Régénère figures, tableaux et faits après un dépôt de résultats.

Retire le label « budget réduit (CPU) » quand les deux log.json ont
atteint train.iterations_complet. Ne relance pas l'entraînement.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from etiquette import comparaison_budget, etiquette_budget

RACINE = Path(__file__).resolve().parents[1]


def lancer(script):
    """Exécute un script du dépôt. S'arrête si le code de retour n'est pas nul."""
    print(" ", sys.executable, script, flush=True)
    subprocess.run([sys.executable, script], cwd=RACINE, check=True)


def remplacer_bloc(chemin, debut, fin, contenu):
    """Remplace le texte entre deux marqueurs, marqueurs compris aux bords."""
    texte = Path(chemin).read_text(encoding="utf-8")
    debut_i = texte.find(debut)
    fin_i = texte.find(fin)
    if debut_i < 0 or fin_i < 0 or fin_i < debut_i:
        raise SystemExit(f"marqueurs absents dans {chemin}")
    nouveau = texte[:debut_i] + debut + "\n" + contenu.rstrip() + "\n" + texte[fin_i:]
    Path(chemin).write_text(nouveau, encoding="utf-8")


def main():
    """Régénère les livrables qui dépendent de results/ et des logs."""
    lancer("scripts/make_curves.py")
    lancer("scripts/make_zooms.py")
    lancer("scripts/make_failures.py")
    lancer("scripts/fill_report_tables.py")
    lancer("scripts/make_facts.py")
    label = etiquette_budget(RACINE)
    comparaison = comparaison_budget(RACINE)
    bloc = "\n\n".join(partie for partie in (label, comparaison) if partie)
    remplacer_bloc(RACINE / "README.md", "<!-- BUDGET -->", "<!-- /BUDGET -->", bloc)
    remplacer_bloc(RACINE / "report" / "main.tex", "% BUDGET", "% /BUDGET", label)
    print("rapport régénéré")


if __name__ == "__main__":
    main()
