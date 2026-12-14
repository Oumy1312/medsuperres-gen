"""Liste les livrables et les chiffres du README ou du rapport absents de results/."""
import re
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]

LIVRABLES = [
    "README.md",
    "DATA_CARD.md",
    ".cursorrules",
    "requirements.txt",
    "configs/data.yaml",
    "configs/A0.yaml",
    "configs/A.yaml",
    "configs/classifier.yaml",
    "configs/eval.yaml",
    "configs/downstream.yaml",
    "configs/figures.yaml",
    "utils/degrade.py",
    "utils/dataset.py",
    "models/generator.py",
    "models/discriminator.py",
    "models/losses.py",
    "train.py",
    "evaluate_image.py",
    "evaluate_downstream.py",
    "classifier/train_classifier.py",
    "scripts/prepare_data.py",
    "scripts/smoke_test.py",
    "scripts/run_pipeline.py",
    "scripts/make_zooms.py",
    "scripts/make_failures.py",
    "scripts/make_curves.py",
    "scripts/fill_report_tables.py",
    "scripts/make_facts.py",
    "scripts/rebuild_report.py",
    "scripts/etiquette.py",
    "scripts/check_deliverables.py",
    "tests/test_degrade.py",
    "tests/test_losses.py",
    "kaggle/run_kaggle.ipynb",
    "report/main.tex",
    "report/results_tables.tex",
    "report/faits_chiffres.md",
    "KAGGLE_INSTRUCTIONS.md",
    "splits/train.txt",
    "splits/val.txt",
    "splits/test.txt",
    "stats.json",
    "checkpoints/A0/best.pt",
    "checkpoints/A0/log.json",
    "checkpoints/A/best.pt",
    "checkpoints/A/log.json",
    "checkpoints/classifier/seed0/best.pt",
    "checkpoints/classifier/seed1/best.pt",
    "checkpoints/classifier/seed2/best.pt",
    "results/image_metrics.csv",
    "results/per_image.csv",
    "results/downstream.csv",
    "results/downstream.json",
    "results/predictions.csv",
    "results/classifier_weights.json",
    "results/timing.json",
    "figures/zooms.png",
    "figures/failures.png",
    "figures/curves_a0_a.png",
]


def chiffres(texte):
    """Nombres entiers ou décimaux, virgule ou point."""
    return re.findall(r"\d+(?:[.,]\d+)?", texte)


def sources(dossier):
    """Texte concaténé des fichiers d'un dossier."""
    if not dossier.exists():
        return ""
    morceaux = []
    for chemin in dossier.rglob("*"):
        if chemin.is_file():
            morceaux.append(chemin.read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(morceaux)


def main():
    print("Livrables")
    for relatif in LIVRABLES:
        ok = (RACINE / relatif).exists()
        marque = "x" if ok else " "
        print(f"[{marque}] {relatif}")

    texte_results = sources(RACINE / "results")
    texte_configs = sources(RACINE / "configs") + "\n" + (RACINE / "stats.json").read_text(encoding="utf-8")
    manquants = []
    for nom in (
        "README.md",
        "report/main.tex",
        "report/results_tables.tex",
        "report/faits_chiffres.md",
        "KAGGLE_INSTRUCTIONS.md",
    ):
        contenu = (RACINE / nom).read_text(encoding="utf-8")
        for nombre in chiffres(contenu):
            forme = nombre.replace(",", ".")
            forme_virgule = forme.replace(".", ",")
            if forme in texte_results or nombre in texte_results or forme_virgule in texte_results:
                continue
            origine = "configs ou stats.json" if (
                forme in texte_configs or nombre in texte_configs
            ) else "aucune source results/"
            manquants.append((nom, nombre, origine))
    print("\nChiffres du README ou du rapport sans correspondance dans results/")
    if not manquants:
        print("(aucun)")
    else:
        deja = set()
        for nom, nombre, origine in manquants:
            cle = (nom, nombre, origine)
            if cle in deja:
                continue
            deja.add(cle)
            print(f"- {nom} : {nombre} ({origine})")


if __name__ == "__main__":
    main()
