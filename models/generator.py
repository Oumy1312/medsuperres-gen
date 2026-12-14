"""Générateur SRResNet (super-résolution x4, images dans [0, 1]).

Architecture reprise de https://github.com/leftthomas/SRGAN
(Ledig et al.) : conv 9x9, blocs résiduels conv-BN-PReLU-conv-BN,
saut long, deux montées PixelShuffle x2, conv 9x9.
Aucun poids préentraîné n'est chargé. La sortie n'a pas de tanh :
les cibles du projet sont dans [0, 1], pas dans [-1, 1].
Tous les entiers d'architecture viennent du YAML.
"""
import math

import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Bloc résiduel : conv, BN, PReLU, conv, BN, puis addition de l'entrée."""

    def __init__(self, channels, kernel):
        super().__init__()
        padding = kernel // 2
        self.conv1 = nn.Conv2d(channels, channels, kernel, padding=padding)
        self.bn1 = nn.BatchNorm2d(channels)
        self.prelu = nn.PReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel, padding=padding)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = self.bn1(self.conv1(x))
        residual = self.prelu(residual)
        residual = self.bn2(self.conv2(residual))
        return x + residual


class UpsampleBlock(nn.Module):
    """Montée d'échelle : conv, PixelShuffle, PReLU."""

    def __init__(self, channels, factor, kernel):
        super().__init__()
        self.conv = nn.Conv2d(
            channels, channels * factor * factor, kernel, padding=kernel // 2,
        )
        self.pixel_shuffle = nn.PixelShuffle(factor)
        self.prelu = nn.PReLU()

    def forward(self, x):
        return self.prelu(self.pixel_shuffle(self.conv(x)))


class SRResNet(nn.Module):
    """SRResNet. `scale` doit être une puissance de `upsample_factor`."""

    def __init__(self, cfg):
        super().__init__()
        model = cfg["model"]
        channels = int(model["base_channels"])
        scale = int(model["scale"])
        factor = int(model["upsample_factor"])
        n_ups = int(round(math.log(scale, factor)))
        if factor ** n_ups != scale:
            raise ValueError(f"scale {scale} incompatible avec upsample_factor {factor}")

        kernel_head = int(model["kernel_head"])
        kernel_tail = int(model["kernel_tail"])
        in_channels = int(model["in_channels"])
        out_channels = int(model["out_channels"])
        kernel_res = int(model["kernel_residual"])
        kernel_up = int(model["kernel_upsample"])

        self.head = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_head, padding=kernel_head // 2),
            nn.PReLU(),
        )
        blocks = [ResidualBlock(channels, kernel_res) for _ in range(int(model["num_blocks"]))]
        self.residuals = nn.Sequential(*blocks)
        self.mid = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_res, padding=kernel_res // 2),
            nn.BatchNorm2d(channels),
        )
        self.upsample = nn.Sequential(
            *[UpsampleBlock(channels, factor, kernel_up) for _ in range(n_ups)]
        )
        self.tail = nn.Conv2d(channels, out_channels, kernel_tail, padding=kernel_tail // 2)

    def forward(self, x):
        # Saut long autour des blocs résiduels, comme dans SRResNet.
        head = self.head(x)
        body = self.mid(self.residuals(head))
        return self.tail(self.upsample(head + body))


def charger_generateur(cfg, chemin, device):
    """Charge le générateur du checkpoint choisi sur la validation (`best.pt`)."""
    modele = SRResNet(cfg)
    etat = torch.load(chemin, map_location=device, weights_only=False)
    modele.load_state_dict(etat["generator"])
    modele.to(device)
    modele.eval()
    return modele
