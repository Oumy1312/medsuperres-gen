"""Discriminateur PatchGAN pour le mode A.

Les blocs conv / BatchNorm / LeakyReLU reprennent l'organisation du
discriminateur de https://github.com/leftthomas/SRGAN.
Différence volontaire : pas de sigmoïde finale. La sortie est une carte
de patches, comparée par la perte LSGAN (MSE), pas par une BCE.
Aucun poids préentraîné.
"""
from torch import nn


class PatchGAN(nn.Module):
    """Carte de patches. Tous les entiers viennent du YAML, clé `discriminator`."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg["discriminator"]
        entree = int(d["in_channels"])
        base = int(d["base_channels"])
        plafond = int(d["max_channels"])
        noyau = int(d["kernel"])
        pente = float(d["leaky"])
        couches = [
            nn.Conv2d(entree, base, noyau, stride=1, padding=noyau // 2),
            nn.LeakyReLU(pente, inplace=True),
        ]
        canaux = base
        for indice in range(int(d["n_layers"])):
            suivant = min(base * (2 ** (indice + 1)), plafond)
            couches += [
                nn.Conv2d(canaux, suivant, noyau, stride=2, padding=noyau // 2),
                nn.BatchNorm2d(suivant),
                nn.LeakyReLU(pente, inplace=True),
            ]
            canaux = suivant
        couches.append(nn.Conv2d(canaux, 1, noyau, stride=1, padding=noyau // 2))
        self.net = nn.Sequential(*couches)

    def forward(self, x):
        return self.net(x)
