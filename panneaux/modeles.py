"""Réseaux : U-Net conditionnel (générateur et diffusion) et discriminateur.

Condition commune : la classe du panneau et les 4 niveaux d'usure.
Images entre -1 et 1, au format (B, 3, 64, 64).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm

from .classes import NB_CLASSES
from .usure import TYPES

NB_NIVEAUX = len(TYPES)
CANAUX_BRUIT = 4


def _groupes(c):
    return nn.GroupNorm(8, c)  # « base » doit donc être un multiple de 8


def encoder_temps(t, dim):
    """Encodage sinusoïdal du temps t / T, entre 0 et 1."""
    f = torch.exp(-math.log(10_000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = 1000 * t[:, None] * f
    return torch.cat([a.sin(), a.cos()], 1)


class Condition(nn.Module):
    """Classe + niveaux d'usure -> un vecteur."""

    def __init__(self, dim):
        super().__init__()
        self.classe = nn.Embedding(NB_CLASSES, dim)
        self.niveaux = nn.Sequential(nn.Linear(NB_NIVEAUX, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, classe, niveaux):
        return self.classe(classe) + self.niveaux(niveaux * 2 - 1)


class BlocResiduel(nn.Module):
    """Bloc résiduel modulé par la condition (FiLM)."""

    def __init__(self, entree, sortie, dim, abandon=0.0):
        super().__init__()
        self.n1, self.c1 = _groupes(entree), nn.Conv2d(entree, sortie, 3, padding=1)
        self.film = nn.Linear(dim, 2 * sortie)
        self.n2, self.c2 = _groupes(sortie), nn.Conv2d(sortie, sortie, 3, padding=1)
        self.abandon = nn.Dropout(abandon)
        self.raccourci = nn.Conv2d(entree, sortie, 1) if entree != sortie else nn.Identity()
        nn.init.zeros_(self.c2.weight); nn.init.zeros_(self.c2.bias)

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        echelle, decalage = self.film(F.silu(e))[:, :, None, None].chunk(2, 1)
        h = self.n2(h) * (1 + echelle) + decalage
        return self.raccourci(x) + self.c2(self.abandon(F.silu(h)))


class Attention(nn.Module):
    def __init__(self, c, tetes=4):
        super().__init__()
        self.tetes, self.norme = tetes, _groupes(c)
        self.qkv, self.sortie = nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.sortie.weight); nn.init.zeros_(self.sortie.bias)

    def forward(self, x):
        b, c, h, l = x.shape
        q, k, v = (self.qkv(self.norme(x)).reshape(b, 3, self.tetes, c // self.tetes, h * l)
                   .transpose(-1, -2).unbind(1))
        y = F.scaled_dot_product_attention(q, k, v)
        return x + self.sortie(y.transpose(-1, -2).reshape(b, c, h, l))


class UNet(nn.Module):
    """U-Net à 4 résolutions (64, 32, 16, 8), avec attention en 16 et 8."""

    def __init__(self, entree, base=64, mult=(1, 2, 3, 4), blocs=2, temps=False, abandon=0.0):
        super().__init__()
        dim, self.base, self.temps = 4 * base, base, temps
        self.condition = Condition(dim)
        if temps:
            self.mlp_temps = nn.Sequential(nn.Linear(base, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.debut = nn.Conv2d(entree, base, 3, padding=1)
        self.descente, self.montee = nn.ModuleList(), nn.ModuleList()
        c, sauts, fin = base, [base], len(mult) - 1
        for i, m in enumerate(mult):
            for _ in range(blocs):
                self.descente.append(self._etage(c, base * m, dim, i >= 2, abandon))
                c = base * m
                sauts.append(c)
            if i < fin:
                self.descente.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
                sauts.append(c)
        self.milieu = nn.ModuleList([self._etage(c, c, dim, True, abandon),
                                     self._etage(c, c, dim, False, abandon)])
        for i, m in reversed(list(enumerate(mult))):
            for _ in range(blocs + 1):
                self.montee.append(self._etage(c + sauts.pop(), base * m, dim, i >= 2, abandon))
                c = base * m
            if i:
                self.montee.append(nn.Conv2d(c, c, 3, padding=1))
        self.fin = nn.Sequential(_groupes(c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))
        nn.init.zeros_(self.fin[-1].weight); nn.init.zeros_(self.fin[-1].bias)

    @staticmethod
    def _etage(entree, sortie, dim, attention, abandon):
        return nn.ModuleList([BlocResiduel(entree, sortie, dim, abandon),
                              Attention(sortie) if attention else nn.Identity()])

    def forward(self, x, classe, niveaux, t=None):
        e = self.condition(classe, niveaux)
        if self.temps:
            e = e + self.mlp_temps(encoder_temps(t, self.base))
        h = self.debut(x)
        sauts = [h]
        for m in self.descente:
            h = m(h) if isinstance(m, nn.Conv2d) else m[1](m[0](h, e))
            sauts.append(h)
        for bloc, att in self.milieu:
            h = att(bloc(h, e))
        for m in self.montee:
            if isinstance(m, nn.Conv2d):
                h = m(F.interpolate(h, scale_factor=2.0, mode="nearest"))
            else:
                h = m[1](m[0](torch.cat([h, sauts.pop()], 1), e))
        return self.fin(h)


class Generateur(nn.Module):
    """CGAN : panneau propre + bruit + condition -> panneau usé.

    Il prédit une *modification* du panneau propre : au départ, il ne change rien.
    """

    def __init__(self, base=32):
        super().__init__()
        self.unet = UNet(3 + CANAUX_BRUIT, base)

    def forward(self, propre, classe, niveaux, bruit=None):
        if bruit is None:
            b, _, h, l = propre.shape
            bruit = torch.randn(b, CANAUX_BRUIT, h, l, device=propre.device)
        delta = self.unet(torch.cat([propre, bruit], 1), classe, niveaux)
        return (propre + 2 * torch.tanh(delta)).clamp(-1, 1)


class Discriminateur(nn.Module):
    """PatchGAN à projection. Il juge le couple (usé, propre) et estime les niveaux d'usure."""

    def __init__(self, base=64):
        super().__init__()
        cs = [6, base, 2 * base, 4 * base, 4 * base]
        couches = []
        for a, b in zip(cs, cs[1:]):
            couches += [spectral_norm(nn.Conv2d(a, b, 4, stride=2, padding=1)), nn.LeakyReLU(0.2)]
        self.corps = nn.Sequential(*couches)
        self.patch = spectral_norm(nn.Conv2d(cs[-1], 1, 3, padding=1))
        self.condition = Condition(cs[-1])
        self.niveaux = nn.Linear(cs[-1], NB_NIVEAUX)

    def forward(self, use, propre, classe, niveaux):
        h = self.corps(torch.cat([use, propre], 1))
        e = F.normalize(self.condition(classe, niveaux), dim=1) * h.shape[1] ** 0.5
        projection = (h * e[:, :, None, None]).mean(1, keepdim=True)
        return self.patch(h) + projection, self.niveaux(h.mean((2, 3)))
