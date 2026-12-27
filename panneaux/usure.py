"""Simulation paramétrée de l'usure d'un panneau.

GTSRB n'annote pas l'usure. On la crée donc avec quatre mécanismes, chacun réglé
par un niveau de 0 (neuf) à 1 (très usé). Pour une même graine, augmenter un
niveau aggrave le *même* défaut au lieu d'en tirer un nouveau.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter

TYPES = ("decoloration", "rouille", "salete", "rayures")
MAX_RAYURES = 16


def _bruit(rng, n, echelles=(12, 6, 3)):
    """Bruit fractal lisse, normalisé entre 0 et 1."""
    total = np.zeros((n, n))
    for i, s in enumerate(echelles):
        b = gaussian_filter(rng.standard_normal((n, n)), s, mode="reflect")
        total += b / b.std() * 0.6 ** i
    return (total - total.min()) / (np.ptp(total) + 1e-8)


def _melanger(img, couleur, alpha):
    return img + (couleur - img) * alpha[..., None]


def _luminance(img):
    return img @ np.array([0.299, 0.587, 0.114])


def _decoloration(img, m, s, lumiere, rng):
    # Les pigments rouges pâlissent plus vite que les autres sous les UV.
    gris = _luminance(img)
    rouge = np.clip((img[..., 0] - img[..., 1:].max(-1)) / (lumiere * 0.5), 0, 1)
    force = s * (0.75 + 0.25 * _bruit(rng, len(img)))
    out = _melanger(img, gris[..., None], force * (0.6 + 0.3 * rouge))
    pale = lumiere * np.array([0.93, 0.92, 0.87])
    return _melanger(out, pale, force * (0.40 + 0.25 * rouge))


def _rouille(img, m, s, lumiere, rng):
    # Elle part des bords et s'étend : la surface atteinte suit le niveau.
    n = len(img)
    dist = distance_transform_edt(m > 0.5)
    bord = 1 - dist / (dist.max() + 1e-8)
    champ = 0.6 * _bruit(rng, n, (7, 3, 1.5)) + 0.4 * bord
    grain = _bruit(rng, n, (3, 1, 0.6))[..., None]
    if not (m > 0.5).any():
        return img
    seuil = np.quantile(champ[m > 0.5], 1 - 0.55 * s)
    alpha = np.clip((champ - seuil) / 0.06 + 0.5, 0, 1) * min(1.0, 4 * s) * 0.92
    teinte = np.array([0.36, 0.18, 0.09]) * (1 - grain) + np.array([0.72, 0.38, 0.16]) * grain
    return _melanger(img, teinte * lumiere, alpha)


def _salete(img, m, s, lumiere, rng):
    # Film de poussière plus épais en bas, avec des éclaboussures de boue.
    n = len(img)
    bas = np.linspace(0, 1, n)[:, None]
    film = 0.60 * s * np.clip(0.25 + 0.55 * _bruit(rng, n) + 0.35 * bas, 0, 1)
    out = _melanger(img, np.array([0.47, 0.41, 0.32]) * lumiere, film)
    taches = _bruit(rng, n, (4, 2, 1)) + 0.15 * bas
    seuil = np.quantile(taches, 1 - 0.30 * s)
    alpha = np.clip((taches - seuil) / 0.05, 0, 1) * 0.8
    return _melanger(out, np.array([0.30, 0.25, 0.18]) * lumiere, alpha)


def _rayures(img, m, s, lumiere, rng):
    n, k = len(img), 4
    nb = int(np.ceil(s * MAX_RAYURES))
    out = img
    # Tout est tiré à l'avance : le hasard ne dépend pas du niveau.
    centres, angles = rng.uniform(0.1, 0.9, (MAX_RAYURES, 2)), rng.normal(0.6, 0.7, MAX_RAYURES)
    longs, claires = rng.uniform(0.15, 0.55, MAX_RAYURES), rng.random(MAX_RAYURES) < 0.7
    for clair, ton in ((True, [0.88, 0.88, 0.90]), (False, [0.20, 0.19, 0.19])):
        calque = Image.new("L", (n * k, n * k))
        d = ImageDraw.Draw(calque)
        for i in range(nb):
            if claires[i] == clair:
                v = np.array([np.cos(angles[i]), np.sin(angles[i])]) * longs[i] / 2
                pts = np.concatenate([centres[i] - v, centres[i] + v]) * n * k
                d.line(tuple(pts), fill=255, width=2 + i % 3)  # 0,5 à 1 pixel
        alpha = np.asarray(calque.resize((n, n), Image.BOX), dtype=float) / 255
        out = _melanger(out, np.array(ton) * lumiere, alpha * (0.55 + 0.35 * s))
    return out


_EFFETS = dict(zip(TYPES, (_decoloration, _rouille, _salete, _rayures)))


def appliquer_usure(image, masque, niveaux, graine=0) -> np.ndarray:
    """Use un panneau.

    image   : uint8 (H, H, 3) ; masque : surface du panneau (H, H), entre 0 et 1
    niveaux : 4 valeurs entre 0 et 1, dans l'ordre de TYPES
    """
    niveaux = np.asarray(niveaux, dtype=float)
    if niveaux.shape != (len(TYPES),) or (niveaux < 0).any() or (niveaux > 1).any():
        raise ValueError(f"niveaux doit contenir {len(TYPES)} valeurs entre 0 et 1")
    propre = image.astype(float) / 255
    zone = masque > 0.5
    # Blanc local : l'usure garde l'éclairage de la photo (nuit, ombre, soleil).
    lumiere = max(0.08, np.quantile(_luminance(propre)[zone], 0.95)) if zone.any() else 1.0
    out = propre
    for i, (nom, s) in enumerate(zip(TYPES, niveaux)):
        if s > 0:
            out = _EFFETS[nom](out, masque, s, lumiere, np.random.default_rng([graine, i]))
    out = _melanger(propre, np.clip(out, 0, 1), masque)
    return np.round(out * 255).astype(np.uint8)


def tirer_niveaux(rng) -> np.ndarray:
    """Tire une usure pour l'entraînement : 10 % neuf, sinon 1 à 3 défauts."""
    niveaux = np.zeros(len(TYPES), dtype=np.float32)
    if rng.random() >= 0.1:
        choix = rng.choice(len(TYPES), rng.integers(1, 4), replace=False)
        niveaux[choix] = rng.uniform(0.1, 1.0, len(choix))
    return niveaux
