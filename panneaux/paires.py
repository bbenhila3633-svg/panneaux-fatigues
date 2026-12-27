"""Paires (propre, usé) précalculées : l'usure se simule sur le processeur, une seule fois."""
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from .donnees import masque_panneau
from .usure import appliquer_usure, tirer_niveaux


def _user(arg):
    img, classe, boite, graine = arg
    niveaux = tirer_niveaux(np.random.default_rng([graine, 99]))
    return appliquer_usure(img, masque_panneau(classe, boite), niveaux, graine), niveaux


def fabriquer(x, y, boites, versions=1, graine=0):
    """Renvoie les images usées, leurs niveaux et l'indice de l'image propre."""
    idx = np.tile(np.arange(len(x)), versions)
    args = ((x[i], y[i], boites[i], graine * 10_000_000 + n) for n, i in enumerate(idx))
    with Pool(os.cpu_count()) as p:
        uses, niveaux = zip(*p.imap(_user, args, chunksize=64))
    return np.stack(uses), np.stack(niveaux), idx


class Paires:
    """Paires gardées en mémoire sur le GPU, en uint8."""

    def __init__(self, donnees, partie, appareil, versions=1, cache=None, limite=None):
        if partie not in ("train", "val"):
            raise ValueError("Le test est réservé à l'évaluation finale.")
        with np.load(donnees) as d:
            choix = np.flatnonzero(d["val"] == (partie == "val"))[:limite]
            x, y, b = (d[k][choix] for k in ("x_train", "y_train", "boite_train"))
        cache = Path(cache) if cache else None
        if cache and cache.exists():
            with np.load(cache) as f:
                u, n, i = f["u"], f["n"], f["i"]
            if len(u) != len(x) * versions:
                raise ValueError(f"{cache} ne correspond plus aux données : supprimez-le.")
        else:
            u, n, i = fabriquer(x, y, b, versions, graine=int(partie == "val"))
            if cache:
                np.savez(cache, u=u, n=n, i=i)
        self.propre, self.use = (torch.from_numpy(a).permute(0, 3, 1, 2).to(appareil) for a in (x, u))
        self.classe, self.niveaux, self.i = (torch.from_numpy(a).to(appareil) for a in (y, n, i))

    def __len__(self):
        return len(self.use)

    def prendre(self, j):
        i = self.i[j]
        return (self.propre[i].float() / 127.5 - 1, self.use[j].float() / 127.5 - 1,
                self.classe[i], self.niveaux[j])

    def lot(self, taille):
        return self.prendre(torch.randint(len(self), (taille,), device=self.use.device))


def _user_avec(arg):
    img, classe, boite, niveaux, graine = arg
    return appliquer_usure(img, masque_panneau(classe, boite), niveaux, graine)


def simuler(x, y, boites, niveaux, graine):
    """Use les panneaux avec des niveaux imposés ; changer la graine change le hasard."""
    args = ((x[i], y[i], boites[i], niveaux[i], graine * 10_000_000 + i) for i in range(len(x)))
    with Pool(os.cpu_count()) as p:
        return np.stack(list(p.imap(_user_avec, args, chunksize=64)))
