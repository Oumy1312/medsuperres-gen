"""Pertes A0 et A. Pas de VGG.

A0 : L1.
A : L1 + lambda_adv * LSGAN. Le discriminateur n'a pas de sigmoïde :
la LSGAN compare sa carte de patches à 0 (faux) ou 1 (réel) par MSE.
"""
import torch
import torch.nn.functional as F
from torch import nn


def perte_l1():
    """Perte pixel à pixel, images dans [0, 1]."""
    return nn.L1Loss()


def perte_lsgan_discriminateur(pred_reel, pred_faux):
    """LSGAN du discriminateur : réel vers 1, faux vers 0."""
    cible_reelle = torch.ones_like(pred_reel)
    cible_fausse = torch.zeros_like(pred_faux)
    perte_reelle = F.mse_loss(pred_reel, cible_reelle)
    perte_fausse = F.mse_loss(pred_faux, cible_fausse)
    return 0.5 * (perte_reelle + perte_fausse)


def perte_lsgan_generateur(pred_faux):
    """LSGAN du générateur : le faux doit être classé comme réel."""
    return F.mse_loss(pred_faux, torch.ones_like(pred_faux))
