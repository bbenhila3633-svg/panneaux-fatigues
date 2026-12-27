"""Réseaux d'évaluation, indépendants des modèles génératifs.

- reconnaisseur : classe du panneau à partir de l'image seule ;
- jauge : 4 niveaux d'usure à partir du couple (usé, propre).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from .classes import NB_CLASSES
from .modeles import NB_NIVEAUX


class _Bloc(nn.Module):
    def __init__(self, a, b, pas):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(a, b, 3, pas, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
            nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        self.g = (nn.Identity() if a == b and pas == 1 else
                  nn.Sequential(nn.Conv2d(a, b, 1, pas, bias=False), nn.BatchNorm2d(b)))

    def forward(self, x):
        return F.relu(self.f(x) + self.g(x))


def reseau(entrees, sorties, base=32):
    """Petit ResNet pour des images 64x64."""
    couches = [nn.Conv2d(entrees, base, 3, 2, 1, bias=False), nn.BatchNorm2d(base), nn.ReLU()]
    c = base
    for b, pas in ((base, 1), (2 * base, 2), (4 * base, 2), (8 * base, 2)):
        couches += [_Bloc(c, b, pas), _Bloc(b, b, 1)]
        c = b
    return nn.Sequential(*couches, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2),
                         nn.Linear(c, sorties))


def normaliser(x):
    """uint8 (0 à 255) -> réel (-1 à 1)."""
    return x.float() / 127.5 - 1


def secouer(x):
    """Augmentation légère : rotation, zoom, décalage, lumière. Pas de miroir (gauche / droite)."""
    b, dev = len(x), x.device
    u = lambda e: (torch.rand(b, device=dev) * 2 - 1) * e
    angle, zoom = u(10 * math.pi / 180), 1 + u(0.1)
    co, si = zoom * angle.cos(), zoom * angle.sin()
    theta = torch.stack([torch.stack([co, -si, u(0.1)], 1), torch.stack([si, co, u(0.1)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False),
                      padding_mode="border", align_corners=False)
    return ((x + 1) * (1 + u(0.3))[:, None, None, None] - 1).clamp(-1, 1)


def entrainer(sortie, lot, appareil, iterations=3000, base=32, graine=0):
    """Entraîne un juge. lot() renvoie (entrée, cible) ; cible entière = classes, réelle = niveaux."""
    etat = torch.random.get_rng_state()
    torch.manual_seed(graine)
    x, y = lot()
    m = reseau(x.shape[1], sortie, base).to(appareil).train()
    o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, total_steps=iterations, pct_start=0.2)
    echelle = torch.amp.GradScaler(enabled=appareil == "cuda")
    for _ in range(iterations):
        x, y = lot()
        x = secouer(x)
        with torch.autocast(appareil, torch.float16, enabled=appareil == "cuda"):
            p = m(x)
        p = p.float()
        perte = F.mse_loss(p.sigmoid(), y) if y.is_floating_point() else F.cross_entropy(p, y, label_smoothing=0.05)
        o.zero_grad(set_to_none=True)
        echelle.scale(perte).backward()
        echelle.unscale_(o)
        nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        echelle.step(o)
        echelle.update()
        plan.step()
    torch.random.set_rng_state(etat)
    return m.eval()


@torch.no_grad()
def predire(m, x, propre=None, taille=512):
    """Sorties brutes pour des images uint8 (N, 3, 64, 64)."""
    dev = next(m.parameters()).device
    s = []
    for i in range(0, len(x), taille):
        e = normaliser(x[i:i + taille].to(dev))
        if propre is not None:
            e = torch.cat([e, normaliser(propre[i:i + taille].to(dev))], 1)
        s.append(m(e).float())
    return torch.cat(s)


def lots(x, cible, appareil, propre=None, taille=128):
    """Tire des lots au hasard dans des images uint8."""
    def lot():
        j = torch.randint(len(x), (taille,), device=x.device)
        e = normaliser(x[j].to(appareil))
        if propre is not None:
            e = torch.cat([e, normaliser(propre[j].to(appareil))], 1)
        return e, cible[j].to(appareil)
    return lot


def juges(x, y, use, niveaux, appareil, dossier=None, iterations=3000, base=32):
    """Entraîne (ou recharge) les deux juges sur les photos propres et l'usure simulée."""
    res = {}
    for nom, sortie, lot in (
            ("reconnaisseur", NB_CLASSES, lots(torch.cat([x, use]), torch.cat([y, y]), appareil)),
            ("jauge", NB_NIVEAUX, lots(use, niveaux, appareil, propre=x))):
        f = dossier / f"{nom}.pt" if dossier else None
        if f and f.exists():
            m = reseau(3 if nom == "reconnaisseur" else 6, sortie, base).to(appareil)
            m.load_state_dict(torch.load(f, map_location=appareil, weights_only=True))
            res[nom] = m.eval()
            continue
        res[nom] = entrainer(sortie, lot, appareil, iterations, base)
        if f:
            f.parent.mkdir(parents=True, exist_ok=True)
            torch.save(res[nom].state_dict(), f)
    return res
