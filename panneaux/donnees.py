"""Lecture et préparation de GTSRB (archives officielles, sans extraction)."""
import csv
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .classes import NB_CLASSES, forme

TAILLE = 64
MARGE = 0.08  # contexte gardé autour du panneau, en fraction de son côté
ARCHIVES = {
    "train": "GTSRB_Final_Training_Images.zip",
    "test": "GTSRB_Final_Test_Images.zip",
    "verite": "GTSRB_Final_Test_GT.zip",
}


def recadrer(image: Image.Image, roi) -> tuple[np.ndarray, np.ndarray]:
    """Recadre autour du panneau et redimensionne en 64x64.

    Renvoie l'image et la boîte du panneau (x1, y1, x2, y2) dans le nouveau repère.
    """
    x1, y1, x2, y2 = roi
    m = MARGE * max(x2 - x1, y2 - y1)
    g, h = max(0.0, x1 - m), max(0.0, y1 - m)
    d, b = min(float(image.width), x2 + m), min(float(image.height), y2 + m)
    img = image.convert("RGB").resize((TAILLE, TAILLE), Image.BICUBIC, box=(g, h, d, b))
    ex, ey = TAILLE / (d - g), TAILLE / (b - h)
    boite = [(x1 - g) * ex, (y1 - h) * ey, (x2 - g) * ex, (y2 - h) * ey]
    return np.asarray(img), np.array(boite, dtype=np.float32)


def masque_panneau(classe: int, boite) -> np.ndarray:
    """Masque doux (0 à 1) de la surface du panneau, d'après sa forme."""
    k = 4  # suréchantillonnage, pour des bords lisses
    x1, y1, x2, y2 = (float(v) * k for v in boite)
    l, h = x2 - x1, y2 - y1
    pts = {
        "triangle": [(.5, 0), (1, 1), (0, 1)],
        "triangle_inverse": [(0, 0), (1, 0), (.5, 1)],
        "losange": [(.5, 0), (1, .5), (.5, 1), (0, .5)],
        "octogone": [(.29, 0), (.71, 0), (1, .29), (1, .71),
                     (.71, 1), (.29, 1), (0, .71), (0, .29)],
    }
    im = Image.new("L", (TAILLE * k, TAILLE * k))
    dessin, f = ImageDraw.Draw(im), forme(int(classe))
    if f == "cercle":
        dessin.ellipse((x1, y1, x2, y2), fill=255)
    else:
        dessin.polygon([(x1 + a * l, y1 + c * h) for a, c in pts[f]], fill=255)
    return np.asarray(im.resize((TAILLE, TAILLE), Image.BOX), dtype=np.float32) / 255


def _lignes(archive, nom):
    return csv.DictReader(io.StringIO(archive.read(nom).decode("utf-8")), delimiter=";")


def _lire(archive, nom, ligne):
    roi = [float(ligne[c]) for c in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2")]
    with Image.open(io.BytesIO(archive.read(nom))) as im:
        img, boite = recadrer(im, roi)
    return img, boite, min(roi[2] - roi[0], roi[3] - roi[1])


def separer_par_piste(y, piste, part_val=0.15, graine=0) -> np.ndarray:
    """Validation par *pistes* : True = validation.

    Une piste contient une trentaine de photos du même panneau physique. Un
    tirage image par image mettrait des quasi-doublons des deux côtés.
    """
    rng, val = np.random.default_rng(graine), np.zeros(len(y), bool)
    for c in np.unique(y):
        pistes = np.unique(piste[y == c])
        n = max(1, round(part_val * len(pistes)))
        val |= (y == c) & np.isin(piste, rng.choice(pistes, n, replace=False))
    return val


def preparer(dossier_zip, sortie) -> dict:
    """Construit le fichier .npz utilisé par tout le projet."""
    dossier, res = Path(dossier_zip), {}
    with zipfile.ZipFile(dossier / ARCHIVES["train"]) as a:
        x, y, b, t, cote = [], [], [], [], []
        for nom in sorted(n for n in a.namelist() if n.endswith(".csv")):
            for l in _lignes(a, nom):
                img, boite, c = _lire(a, nom.rsplit("/", 1)[0] + "/" + l["Filename"], l)
                x.append(img); b.append(boite); cote.append(c)
                y.append(int(l["ClassId"])); t.append(int(l["Filename"].split("_")[0]))
    y, t = np.array(y), np.array(t)
    res |= dict(x_train=np.stack(x), y_train=y, boite_train=np.stack(b), piste_train=t,
                cote_train=np.array(cote), val=separer_par_piste(y, t))
    with zipfile.ZipFile(dossier / ARCHIVES["verite"]) as g, \
            zipfile.ZipFile(dossier / ARCHIVES["test"]) as a:
        nom_csv = next(n for n in g.namelist() if n.endswith(".csv"))
        chemins = {n.rsplit("/", 1)[-1]: n for n in a.namelist() if n.endswith(".ppm")}
        lus = [(*_lire(a, chemins[l["Filename"]], l), int(l["ClassId"]))
               for l in _lignes(g, nom_csv)]
    x, b, cote, y = zip(*lus)
    res |= dict(x_test=np.stack(x), y_test=np.array(y), boite_test=np.stack(b),
                cote_test=np.array(cote))
    if set(res["y_train"]) != set(range(NB_CLASSES)):
        raise ValueError("Archive d'entraînement incomplète : des classes manquent.")
    Path(sortie).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(sortie, **res)
    return res
