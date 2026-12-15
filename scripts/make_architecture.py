"""Schéma du pipeline A0 / A pour le rapport et les slides.

Les tailles viennent de configs/data.yaml et configs/A0.yaml.
Le dessin ne calcule aucune métrique.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "figures" / "architecture.png"


def boite(ax, x, y, w, h, texte, fond, bord, taille=9):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.2,rounding_size=0.4",
            facecolor=fond, edgecolor=bord, linewidth=1.4,
        )
    )
    ax.text(
        x + w / 2, y + h / 2, texte,
        ha="center", va="center", fontsize=taille, color="#1f2933",
        linespacing=1.25,
    )


def fleche(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>", mutation_scale=12,
            linewidth=1.2, color="#1d4e89",
        )
    )


def main():
    fig, ax = plt.subplots(figsize=(13.2, 7.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        50, 96, "Pipeline : entrée HR, basse résolution, SRResNet, pertes, évaluation",
        ha="center", va="center", fontsize=13, color="#1f2933", fontweight="bold",
    )

    boite(ax, 4, 78, 22, 12, "Entrée HR\n128×128×3\nvaleurs dans [0, 1]", "#e8f5e9", "#2e7d32")
    ax.text(39, 84, "bicubique ÷ 4", ha="center", va="center", fontsize=8, color="#1d4e89")
    fleche(ax, 27, 84, 51, 84)
    boite(ax, 52, 78, 22, 12, "Entrée du générateur\nLR 32×32×3", "#e3f2fd", "#1565c0")

    ax.text(4, 70, "Générateur SRResNet, commun à A0 et à A. Aucun poids préentraîné.", fontsize=8, color="#37474f")
    blocs = [
        (3, "Conv 9×9\n+ PReLU"),
        (20, "16 blocs\nrésiduels"),
        (37, "Saut long\n+ conv + BN"),
        (54, "Deux\nPixelShuffle ×2"),
        (71, "Conv 9×9"),
        (84, "Sortie SR\n128×128×3"),
    ]
    for x, texte in blocs:
        largeur = 14 if x < 80 else 13
        boite(ax, x, 54, largeur, 12, texte, "#fff8e1", "#ef6c00", taille=8)
    for x1, x2 in ((17, 20), (34, 37), (51, 54), (68, 71)):
        fleche(ax, x1, 60, x2, 60)
    fleche(ax, 63, 78, 63, 67)

    boite(
        ax, 3, 28, 44, 16,
        "A0 — perte L1 seule\ncompare la sortie SR à la HR\nmême générateur, même budget",
        "#e8f5e9", "#2e7d32", taille=9,
    )
    boite(
        ax, 52, 28, 45, 16,
        "A — L1 + λ_adv × LSGAN\nPatchGAN sans sigmoïde, seulement pour A\nλ_adv lu dans configs/A.yaml",
        "#fff3e0", "#e65100", taille=9,
    )
    fleche(ax, 90, 54, 25, 44.2)
    fleche(ax, 90, 54, 74, 44.2)

    boite(
        ax, 3, 6, 94, 16,
        "Évaluation, après le choix du checkpoint sur la validation\n"
        "bicubique sans modèle  ·  PSNR, SSIM  ·  LPIPS (alex)  ·  ResNet-18 gelé, entraîné à part sur les HR\n"
        "Le test ne sert pas à choisir le modèle. Les images ne sont pas un diagnostic.",
        "#f5f5f5", "#616161", taille=9,
    )

    fig.tight_layout()
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SORTIE, dpi=160)
    plt.close(fig)
    print(f"écrit {SORTIE}")


if __name__ == "__main__":
    main()
