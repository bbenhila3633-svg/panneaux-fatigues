"""Crée le quiz : une page HTML autonome, utilisable sans connexion.

    python scripts/creer_quiz.py                        # images du modèle hybride (checkpoints/)
    python scripts/creer_quiz.py --source simulateur    # pour essayer sans modèle

Les panneaux viennent du test de GTSRB. Chacun est montré avec cinq usures croissantes : mêmes
défauts, niveaux de 0,2 à 1.
"""
import argparse
import base64
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image

from panneaux.classes import NB_CLASSES, NOMS, forme
from panneaux.paires import simuler
from reperer_uses import lisible

FAMILLES = ({0, 1, 2, 3, 4, 5, 7, 8}, {6, 32, 41, 42}, {9, 10, 15, 16, 17}, set(range(33, 41)),
            {11, *range(18, 32)}, {11, 12, 13, 14, 17})
SOURCES = dict(hybride="Images générées par notre modèle hybride (CGAN puis diffusion), à partir de photos du test de GTSRB.",
               simulateur="Version d'essai : usure créée par le simulateur, à partir de photos du test de GTSRB.")


def voisins(classe):
    """Mauvaises réponses plausibles : même famille, puis même forme."""
    f = next(g for g in FAMILLES if classe in g) - {classe}
    if len(f) < 3:
        f |= {c for c in range(NB_CLASSES) if forme(c) == forme(classe)} - {classe}
    return sorted(f)


def choisir(d, par_classe, cote_min=36):
    """Les photos les plus nettes de chaque classe, en évitant deux vues du même panneau."""
    x, y = d["x_test"], d["y_test"]
    centre = x[:, 16:48, 16:48].astype(np.float32)
    gris = centre.mean(-1)
    nettete = np.abs(4 * gris[:, 1:-1, 1:-1] - gris[:, :-2, 1:-1] - gris[:, 2:, 1:-1]
                     - gris[:, 1:-1, :-2] - gris[:, 1:-1, 2:]).mean((1, 2))
    note = centre.std((1, 2, 3)) - 0.5 * np.abs(centre.mean((1, 2, 3)) - 130) + 3 * nettete
    v = x.reshape(len(x), 16, 4, 16, 4, 3).mean((2, 4)).reshape(len(x), -1)
    v = v - v.mean(1, keepdims=True)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
    bon, choix = lisible(x), []
    for c in range(NB_CLASSES):
        i = np.flatnonzero((y == c) & bon & (d["cote_test"] >= cote_min))
        gardes = []
        for k in i[np.argsort(-note[i])]:
            # La deuxième photo ne doit pas être beaucoup moins lisible que la première.
            if all(v[k] @ v[g] < 0.8 for g in gardes) and (not gardes or note[k] > 0.7 * note[gardes[0]]):
                gardes.append(k)
            if len(gardes) == par_classe:
                break
        choix += gardes
    return np.array(choix)


def encoder(img):
    t = io.BytesIO()
    Image.fromarray(img).resize((256, 256), Image.LANCZOS).save(t, "JPEG", quality=84)
    return "data:image/jpeg;base64," + base64.b64encode(t.getvalue()).decode()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--donnees", default="data/gtsrb64.npz")
    p.add_argument("--modeles", type=Path, default=Path("checkpoints"))
    p.add_argument("--source", choices=SOURCES, default="hybride")
    p.add_argument("--pas", type=int, default=15)
    p.add_argument("--force", type=float, default=0.3)
    p.add_argument("--par-classe", type=int, default=2)
    p.add_argument("--sortie", type=Path, default=Path("quiz/quiz.html"))
    a = p.parse_args()
    with np.load(a.donnees) as f:
        d = {k: f[k] for k in ("x_test", "y_test", "boite_test", "cote_test")}
    i = choisir(d, a.par_classe)
    x, y, b = d["x_test"][i], d["y_test"][i], d["boite_test"][i]
    rng = np.random.default_rng(5)
    sens = np.zeros((len(i), 4), np.float32)
    for s in sens:  # deux ou trois défauts par panneau, dont un à pleine force
        t = rng.permutation(4)[:rng.integers(2, 4)]
        s[t] = rng.uniform(0.5, 1, len(t))
        s /= s.max()
    if a.source == "hybride":
        from panneaux.generation import Modeles
        m = Modeles(a.modeles, "cuda" if torch.cuda.is_available() else "cpu")
        px, py = torch.from_numpy(x.transpose(0, 3, 1, 2).copy()), torch.from_numpy(y)
    images = [x]
    for niveau in range(1, 6):
        n = sens * niveau / 5
        if a.source == "hybride":  # même graine : l'usure s'aggrave au lieu de changer de place
            u, _ = m.generer("hybride", px, py, torch.from_numpy(n), graine=8, pas=a.pas, force=a.force, taille=32)
            images.append(u.numpy().transpose(0, 2, 3, 1))
        else:
            images.append(simuler(x, y, b, n, 8))
        print(f"Usure {niveau}/5", flush=True)
    donnees = dict(id=a.source, source=SOURCES[a.source], noms=NOMS, voisins=[voisins(c) for c in range(NB_CLASSES)],
                   vitrine=int(np.flatnonzero(y == 14)[0]) if (y == 14).any() else 0,
                   panneaux=[dict(classe=int(c), images=[encoder(im[k]) for im in images]) for k, c in enumerate(y)])
    modele = Path(__file__).resolve().parents[1] / "quiz" / "modele.html"
    a.sortie.parent.mkdir(parents=True, exist_ok=True)
    a.sortie.write_text(modele.read_text(encoding="utf-8").replace("__DONNEES__", json.dumps(donnees, ensure_ascii=False)),
                        encoding="utf-8")
    print(f"{len(y)} panneaux, {len(set(y.tolist()))} classes, {a.sortie.stat().st_size / 1e6:.1f} Mo : {a.sortie}")


if __name__ == "__main__":
    main()
