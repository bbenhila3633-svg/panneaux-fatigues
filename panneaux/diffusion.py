"""Diffusion conditionnelle (DDPM) et modèle hybride.

Notations de Ho et al. (2020) : x_0 image, x_t image bruitée, eps bruit, t de 1 à T.
    x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps
"""
import math

import torch
import torch.nn.functional as F


class Diffusion:
    """Processus de bruitage et de débruitage.

    planning : "cosinus" (Nichol et Dhariwal, 2021) ou "lineaire" (DDPM d'origine)
    cible    : "eps", le bruit (DDPM), ou "v" (Salimans et Ho, 2022). Les deux sont
               équivalentes en théorie ; v reste bien définie quand x_t n'est que du bruit.
    """

    def __init__(self, T=1000, planning="cosinus", cible="v"):
        if cible not in ("v", "eps") or planning not in ("cosinus", "lineaire"):
            raise ValueError("cible : v ou eps ; planning : cosinus ou lineaire")
        self.T, self.planning, self.cible = T, planning, cible
        if planning == "cosinus":
            f = torch.cos((torch.arange(T + 1, dtype=torch.float64) / T + 0.008) / 1.008 * math.pi / 2) ** 2
            beta = (1 - f[1:] / f[:-1]).clamp(max=0.999)
        else:
            beta = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
        # Indice 0 = image propre : alpha_bar_0 = 1.
        self.alpha_bar = torch.cat([torch.ones(1, dtype=torch.float64), (1 - beta).cumprod(0)])

    def config(self):
        return dict(T=self.T, planning=self.planning, cible=self.cible)

    def coefficients(self, t):
        """sqrt(alpha_bar_t) et sqrt(1 - alpha_bar_t), au format (B, 1, 1, 1)."""
        ab = self.alpha_bar.to(t.device)[t][:, None, None, None]
        return ab.sqrt().float(), (1 - ab).sqrt().float()

    def bruiter(self, x0, t, eps):
        a, s = self.coefficients(t)
        return a * x0 + s * eps

    def perte(self, unet, propre, use, classe, niveaux):
        """L_simple : erreur quadratique sur la cible, à un instant t tiré au hasard."""
        t = torch.randint(1, self.T + 1, (len(use),), device=use.device)
        eps = torch.randn_like(use)
        a, s = self.coefficients(t)
        entree = torch.cat([a * use + s * eps, propre], 1)
        cible = eps if self.cible == "eps" else a * eps - s * use
        return F.mse_loss(unet(entree, classe, niveaux, t / self.T).float(), cible)

    def _estimer(self, unet, xt, propre, classe, niveaux, t):
        """Estime l'image finale x_0 et le bruit eps contenus dans x_t."""
        a, s = self.coefficients(t)
        sortie = unet(torch.cat([xt, propre], 1), classe, niveaux, t / self.T).float()
        x0 = (xt - s * sortie) / a if self.cible == "eps" else a * xt - s * sortie
        x0 = x0.clamp(-1, 1)
        return x0, (xt - a * x0) / s

    @torch.no_grad()
    def echantillonner(self, unet, propre, classe, niveaux, pas=50, depart=None, force=1.0, eta=0.0):
        """Génère des panneaux usés.

        Diffusion seule : depart=None, on part d'un bruit pur x_T.
        Hybride : depart = image du CGAN, bruitée jusqu'à t = force * T, puis débruitée
        (principe de SDEdit, Meng et al., 2022). force=0 rend l'image du CGAN.
        eta : 0 = DDIM, déterministe (Song et al., 2021) ; 1 = DDPM, avec bruit à chaque pas.
        """
        if depart is None and force != 1.0:
            raise ValueError("Sans image de départ, force doit valoir 1.")
        debut = round(force * self.T)
        if debut == 0:
            return depart
        temps = torch.linspace(debut, 0, min(pas, debut) + 1).round().long().tolist()
        lot = lambda t: torch.full((len(propre),), t, device=propre.device)
        x = torch.randn_like(propre)
        if depart is not None:
            x = self.bruiter(depart, lot(debut), x)
        for t, suivant in zip(temps, temps[1:]):
            x0, eps = self._estimer(unet, x, propre, classe, niveaux, lot(t))
            ab, ab2 = float(self.alpha_bar[t]), float(self.alpha_bar[suivant])
            sigma = eta * math.sqrt((1 - ab2) / (1 - ab) * (1 - ab / ab2))
            x = (math.sqrt(ab2) * x0 + math.sqrt(max(0.0, 1 - ab2 - sigma ** 2)) * eps
                 + sigma * torch.randn_like(x))
        return x

    @torch.no_grad()
    def hybride(self, generateur, unet, propre, classe, niveaux, pas=15, force=0.5):
        """Modèle hybride : le CGAN place l'usure, la diffusion affine les détails."""
        return self.echantillonner(unet, propre, classe, niveaux, pas,
                                   depart=generateur(propre, classe, niveaux), force=force)
