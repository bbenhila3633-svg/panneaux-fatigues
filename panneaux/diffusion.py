"""Diffusion conditionnelle en temps continu et modèle hybride.

Bruitage à variance préservée : x_t = a(t) x_0 + s(t) e, a = cos(pi t / 2), s = sin(pi t / 2).
Le réseau prédit v = a e - s x_0 (Salimans et Ho, 2022), stable même à t = 1.
"""
import math

import torch
import torch.nn.functional as F


def coefficients(t):
    angle = t[:, None, None, None] * math.pi / 2
    return angle.cos(), angle.sin()


def perte_diffusion(unet, propre, use, classe, niveaux):
    t = torch.rand(len(use), device=use.device)
    e = torch.randn_like(use)
    a, s = coefficients(t)
    prediction = unet(torch.cat([a * use + s * e, propre], 1), classe, niveaux, t)
    return F.mse_loss(prediction.float(), a * e - s * use)


@torch.no_grad()
def echantillonner(unet, propre, classe, niveaux, pas=50, depart=None, force=1.0):
    """Échantillonnage DDIM déterministe.

    Diffusion seule : depart=None, on part d'un bruit pur.
    Hybride : depart = image du CGAN, bruitée jusqu'à t = force puis débruitée
    (principe de SDEdit, Meng et al., 2022). force=0 rend l'image du CGAN.
    """
    if depart is None:
        if force != 1.0:
            raise ValueError("Sans image de départ, force doit valoir 1.")
        depart = torch.zeros_like(propre)
    if force == 0:
        return depart
    temps = torch.linspace(force, 0, pas + 1, device=propre.device)
    b = len(propre)
    a, s = coefficients(temps[:1].expand(b))
    x = a * depart + s * torch.randn_like(propre)
    for t, suivant in zip(temps[:-1], temps[1:]):
        a, s = coefficients(t.expand(b))
        v = unet(torch.cat([x, propre], 1), classe, niveaux, t.expand(b)).float()
        x0 = (a * x - s * v).clamp(-1, 1)
        e = (x - a * x0) / s
        a2, s2 = coefficients(suivant.expand(b))
        x = a2 * x0 + s2 * e
    return x0


@torch.no_grad()
def hybride(generateur, unet, propre, classe, niveaux, pas=15, force=0.5):
    """Modèle hybride : le CGAN place l'usure, la diffusion affine les détails."""
    brouillon = generateur(propre, classe, niveaux)
    return echantillonner(unet, propre, classe, niveaux, pas, brouillon, force)
