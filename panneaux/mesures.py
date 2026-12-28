"""Mesures de qualité : FID et KID."""
import csv
from pathlib import Path

import torch


class Tableau:
    """Résultats écrits ligne par ligne : une coupure ne fait perdre que la mesure en cours."""

    def __init__(self, fichier):
        self.fichier, self.lignes = Path(fichier), []
        if self.fichier.exists():
            with open(self.fichier) as f:
                self.lignes = list(csv.DictReader(f))
            print(f"Reprise de {self.fichier} : {len(self.lignes)} lignes", flush=True)

    def contient(self, **valeurs):
        return any(all(l[c] == str(v) for c, v in valeurs.items()) for l in self.lignes)

    def ajouter(self, ligne):
        nouveau = not self.fichier.exists()
        with open(self.fichier, "a", newline="") as f:
            w = csv.DictWriter(f, ligne)
            if nouveau:
                w.writeheader()
            w.writerow(ligne)
        self.lignes.append({c: str(v) for c, v in ligne.items()})
        print(ligne, flush=True)


def _stats(f):
    f = f.double()
    return f.mean(0), torch.cov(f.T)


def fid(f1, f2) -> float:
    """Distance de Fréchet entre deux ensembles de caractéristiques (Heusel et al., 2017)."""
    (m1, c1), (m2, c2) = _stats(f1), _stats(f2)
    val, vec = torch.linalg.eigh(c1)
    racine = (vec * val.clamp(min=0).sqrt()) @ vec.T
    trace = torch.linalg.eigvalsh(racine @ c2 @ racine).clamp(min=0).sqrt().sum()
    return float(((m1 - m2) ** 2).sum() + c1.trace() + c2.trace() - 2 * trace)


def kid(f1, f2, taille=1000, tirages=50) -> float:
    """MMD² sans biais, noyau polynomial (Binkowski et al., 2018). Plus sûr que le FID si N est petit."""
    f1, f2 = f1.double(), f2.double()
    n, d = min(taille, len(f1), len(f2)), f1.shape[1]
    g = torch.Generator().manual_seed(0)
    k = lambda a, b: (a @ b.T / d + 1) ** 3
    total = 0.0
    for _ in range(tirages):
        a = f1[torch.randperm(len(f1), generator=g)[:n].to(f1.device)]
        b = f2[torch.randperm(len(f2), generator=g)[:n].to(f2.device)]
        aa, bb = k(a, a), k(b, b)
        total += (aa.sum() - aa.trace() + bb.sum() - bb.trace()) / (n * (n - 1)) - 2 * k(a, b).mean()
    return float(total / tirages)


class Inception:
    """Caractéristiques d'Inception-v3, avec les poids standards du FID."""

    def __init__(self, appareil):
        from pytorch_fid.inception import InceptionV3
        self.m, self.appareil = InceptionV3([3]).to(appareil).eval(), appareil

    @torch.no_grad()
    def __call__(self, x, taille=64):
        return torch.cat([self.m(x[i:i + taille].to(self.appareil).float() / 255)[0].flatten(1)
                          for i in range(0, len(x), taille)])
