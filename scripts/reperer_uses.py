"""Présélectionne les photos de GTSRB qui montrent peut-être un panneau réellement usé.

Un réseau apprend à estimer l'usure simulée à partir de l'image seule, puis note les vraies
photos. Chaque photo est notée par un réseau qui n'a pas vu son panneau. Le résultat est une
liste de candidats à vérifier à l'œil, pas une annotation.

    python scripts/reperer_uses.py        # crée data/candidats_uses.csv
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from panneaux.juges import entrainer, lots, predire
from panneaux.paires import fabriquer
from panneaux.usure import TYPES


def varier(images, classes, maxi=3, seuil=0.7):
    """Garde au plus `maxi` photos presque identiques, dans l'ordre reçu.

    GTSRB ne dit pas quelles photos du test montrent le même panneau. Les retrouver
    automatiquement n'est pas fiable (vérifié sur les pistes de l'entraînement) : ce filtre
    évite seulement de montrer trop de doublons, il ne décide pas de l'identité du panneau.
    """
    v = images.reshape(len(images), 16, 4, 16, 4, 3).mean((2, 4)).reshape(len(images), -1)
    unite = lambda a: a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    v = unite(v - v.mean(1, keepdims=True))
    for c in np.unique(classes):  # sans le panneau moyen, il reste ce qui est propre au lieu
        v[classes == c] -= v[classes == c].mean(0)
    v, garde = unite(v), []
    for k in range(len(v)):
        voisins = [g for g in garde if classes[g] == classes[k]]
        if (v[voisins] @ v[k] > seuil).sum() < maxi:
            garde.append(k)
    return garde


def lisible(images, clair=90, contraste=45):
    """Écarte les photos trop sombres ou trop ternes pour juger de l'usure."""
    g = images[:, 12:52, 12:52].mean(-1).reshape(len(images), -1)
    bas, haut = np.quantile(g, (0.05, 0.95), axis=1)
    return (haut > clair) & (haut - bas > contraste)


def noter(d, a, appareil):
    """Note d'usure de chaque photo, par des réseaux qui n'ont pas vu le panneau."""
    vt = lambda x: torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
    x, y = d["x_train"], d["y_train"]
    panneau = y * 10_000 + d["piste_train"]
    pli = np.random.default_rng(0).integers(0, 2, panneau.max() + 1)[panneau]
    test = vt(d["x_test"])
    notes, notes_test = np.zeros((len(x), 4)), np.zeros((len(test), 4))
    for k in (0, 1):
        i = np.random.default_rng(k).permutation(np.flatnonzero(pli != k))[:12_000]
        use, niveaux, _ = fabriquer(x[i], y[i], d["boite_train"][i], graine=20 + k)
        images = torch.cat([vt(x[i]), vt(use)])
        cible = torch.cat([torch.zeros(len(i), 4), torch.from_numpy(niveaux)])
        m = entrainer(4, lots(images, cible, appareil), appareil, a.iterations, a.base, graine=k)
        j = np.flatnonzero(pli == k)
        notes[j] = predire(m, vt(x[j])).sigmoid().cpu().numpy()
        notes_test += predire(m, test).sigmoid().cpu().numpy() / 2
        print("Réseau", k + 1, "terminé", flush=True)
    return notes, notes_test


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--donnees", default="data/gtsrb64.npz")
    p.add_argument("--sortie", type=Path, default=Path("data/candidats_uses.csv"))
    p.add_argument("--notes", type=Path, default=Path("data/notes_uses.npz"), help="notes déjà calculées")
    p.add_argument("--iterations", type=int, default=1200)
    p.add_argument("--base", type=int, default=16)
    p.add_argument("--cote-min", type=int, default=32, help="taille minimale du panneau, en pixels")
    p.add_argument("--nombre", type=int, default=200, help="lignes gardées dans chaque partie")
    a = p.parse_args()
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    with np.load(a.donnees) as d:
        d = {k: d[k] for k in d}
    if a.notes.exists():
        with np.load(a.notes) as f:
            notes = dict(train=f["train"], test=f["test"])
    else:
        notes = dict(zip(("train", "test"), noter(d, a, appareil)))
        np.savez(a.notes, **notes)

    lignes = []
    for partie in ("train", "test"):
        x, y, cote = d[f"x_{partie}"], d[f"y_{partie}"], d[f"cote_{partie}"]
        utile = np.flatnonzero((cote >= a.cote_min) & lisible(x))
        if partie == "test":
            utile = utile[np.argsort(-notes[partie][utile].max(1))]
            utile = utile[varier(x[utile], y[utile])]
        # Entraînement : pistes connues, un panneau par ligne. Test : une photo par ligne.
        g = (y * 10_000 + d["piste_train"])[utile] if partie == "train" else utile
        print(f"{partie} : {len(utile)} photos, {len(np.unique(g))} lignes", flush=True)
        for q in np.unique(g):  # montré par sa plus grande photo
            j = utile[g == q]
            n = np.median(notes[partie][j], 0)
            m = j[np.argmax(cote[j])]
            lignes.append(dict(partie=partie, indice=int(m), classe=int(y[m]), note=round(float(n.max()), 4),
                               type=TYPES[int(n.argmax())], photos=" ".join(map(str, j))))
    garde = []
    for partie in ("train", "test"):
        garde += sorted((l for l in lignes if l["partie"] == partie), key=lambda l: -l["note"])[:a.nombre]
    with open(a.sortie, "w", newline="") as f:
        w = csv.DictWriter(f, garde[0])
        w.writeheader()
        w.writerows(garde)
    print(len(garde), "candidats :", a.sortie)


if __name__ == "__main__":
    main()
