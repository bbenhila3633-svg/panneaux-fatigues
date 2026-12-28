"""Les images générées aident-elles à reconnaître des panneaux usés ?

On entraîne le même classifieur, avec le même nombre d'images et d'itérations, en changeant
seulement la source des panneaux usés. On le teste sur des panneaux propres, usés simulés et,
si data/uses_reels.csv existe (colonnes : indice, use, panneau), sur de vrais panneaux usés du test.

    python scripts/utilite.py --pas-diffusion 50 --pas-hybride 15 --force 0.5
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from evaluer import vers_torch
from panneaux.classes import NB_CLASSES
from panneaux.generation import METHODES, Modeles
from panneaux.juges import entrainer, lots, predire
from panneaux.paires import fabriquer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--donnees", default="data/gtsrb64.npz")
    p.add_argument("--reels", type=Path, default=Path("data/uses_reels.csv"))
    p.add_argument("--modeles", type=Path, default=Path("checkpoints"))
    p.add_argument("--sortie", type=Path, default=Path("resultats"))
    p.add_argument("--pas-diffusion", type=int, required=True)
    p.add_argument("--pas-hybride", type=int, required=True)
    p.add_argument("--force", type=float, required=True)
    p.add_argument("--nombre", type=int, default=15000, help="panneaux usés ajoutés")
    p.add_argument("--graines", type=int, default=3)
    p.add_argument("--iterations", type=int, default=3000)
    p.add_argument("--limite", type=int, help="nombre d'images, pour un essai rapide")
    a = p.parse_args()
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    a.sortie.mkdir(parents=True, exist_ok=True)

    with np.load(a.donnees) as d:
        garde = np.flatnonzero(~d["val"])
        if a.limite:
            garde = np.random.default_rng(0).permutation(garde)[:a.limite]
        x, y, b = (d[k][garde] for k in ("x_train", "y_train", "boite_train"))
        xt, yt, bt = d["x_test"], d["y_test"], d["boite_test"]
    j = np.random.default_rng(3).permutation(len(x))[:a.nombre]
    sim, niveaux, _ = fabriquer(x[j], y[j], b[j], graine=11)
    choix = np.random.default_rng(0).permutation(len(xt))[:a.limite]
    tests = {"propre": (vers_torch(xt[choix]), yt[choix]),
             "use_simule": (vers_torch(fabriquer(xt[choix], yt[choix], bt[choix], graine=12)[0]), yt[choix])}
    if a.reels.exists():
        with open(a.reels) as f:
            reels = [l for l in csv.DictReader(f) if l["use"] == "1"]
        vrais = np.array([int(l["indice"]) for l in reels], dtype=int)
        panneau = np.unique([l["panneau"] for l in reels], return_inverse=True)[1]
        tests["use_reel"] = (vers_torch(xt[vrais]), yt[vrais])
        print(f"{len(np.unique(panneau))} panneaux réellement usés, {len(vrais)} photos")
    else:
        print("Pas encore d'annotations réelles :", a.reels)

    xp, yp = vers_torch(x), torch.from_numpy(y)
    modeles = Modeles(a.modeles, appareil)
    print("Itérations d'entraînement :", modeles.iterations, flush=True)
    # « aucune » ajoute les mêmes photos, mais propres : le nombre d'images reste égal.
    ajouts = {"aucune": xp[j], "simulateur": vers_torch(sim)}
    reglages = dict(cgan={}, diffusion=dict(pas=a.pas_diffusion),
                    hybride=dict(pas=a.pas_hybride, force=a.force))
    for m in METHODES:
        ajouts[m], _ = modeles.generer(m, xp[j], yp[j], torch.from_numpy(niveaux), graine=5, **reglages[m])

    lignes = []
    for source, images in ajouts.items():
        ex, ey = torch.cat([xp, images]).to(appareil), torch.cat([yp, yp[j]]).to(appareil)
        for g in range(a.graines):
            m = entrainer(NB_CLASSES, lots(ex, ey, appareil), appareil, a.iterations, graine=g)
            l = dict(source=source, graine=g)
            for nom, (tx, ty) in tests.items():
                juste = predire(m, tx).argmax(1).cpu().numpy() == ty
                if nom == "use_reel":  # chaque panneau compte autant, quel que soit son nombre de photos
                    juste = np.bincount(panneau, juste) / np.bincount(panneau)
                l[nom] = round(100 * float(juste.mean()), 3)
            lignes.append(l)
            print(l, flush=True)
    nom = "utilite_essai" if a.limite else "utilite"
    with open(a.sortie / f"{nom}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, lignes[0])
        w.writeheader()
        w.writerows(lignes)
    print("Résultats :", a.sortie / f"{nom}.csv")


if __name__ == "__main__":
    main()
