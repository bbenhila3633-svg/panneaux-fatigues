"""Les images générées aident-elles à reconnaître des panneaux usés ?

On entraîne le même classifieur, avec le même nombre d'images et d'itérations, en changeant
seulement la source des panneaux usés. On le teste sur des panneaux propres, usés simulés et
réellement usés (annotations/panneaux_uses.csv, voir annotations/README.md). Les panneaux
réellement usés de la partie « train » de GTSRB sont retirés de l'entraînement du classifieur.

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
from panneaux.mesures import Tableau
from panneaux.paires import fabriquer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--donnees", default="data/gtsrb64.npz")
    p.add_argument("--reels", type=Path, default=Path("annotations/panneaux_uses.csv"))
    p.add_argument("--modeles", type=Path, default=Path("checkpoints"))
    p.add_argument("--sortie", type=Path, default=Path("resultats"))
    p.add_argument("--pas-diffusion", type=int, required=True)
    p.add_argument("--pas-hybride", type=int, required=True)
    p.add_argument("--force", type=float, required=True)
    p.add_argument("--nombre", type=int, default=15000, help="panneaux usés ajoutés")
    p.add_argument("--graines", type=int, default=3)
    p.add_argument("--iterations", type=int, default=3000)
    p.add_argument("--limite", type=int, help="nombre d'images, pour un essai rapide")
    p.add_argument("--web", type=Path, help="photos du web (data/web64.npz) : ajoute un second test réel")
    p.add_argument("--panneaux-web", type=Path, default=Path("annotations/panneaux_web.csv"))
    p.add_argument("--nom", default="utilite", help="nom du tableau de résultats")
    p.add_argument("--classifieurs", type=Path, help="dossier où garder les classifieurs entraînés")
    a = p.parse_args()
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    a.sortie.mkdir(parents=True, exist_ok=True)

    with np.load(a.donnees) as d:
        with open(a.reels) as f:
            reels = list(csv.DictReader(f))
        indices = {k: np.array([int(l["indice"]) for l in reels if l["partie"] == k], dtype=int)
                   for k in ("test", "train")}
        piste = d["y_train"] * 10_000 + d["piste_train"]
        retires = np.isin(piste, piste[indices["train"]])  # toutes les photos de ces panneaux
        garde = np.flatnonzero(~d["val"] & ~retires)
        if a.limite:
            garde = np.random.default_rng(0).permutation(garde)[:a.limite]
        x, y, b = (d[k][garde] for k in ("x_train", "y_train", "boite_train"))
        xt, yt, bt = d["x_test"], d["y_test"], d["boite_test"]
        xr = np.concatenate([xt[indices["test"]], d["x_train"][indices["train"]]])
        yr = np.concatenate([yt[indices["test"]], d["y_train"][indices["train"]]])
    noms = [l["panneau"] for k in ("test", "train") for l in reels if l["partie"] == k]
    panneau = np.unique(noms, return_inverse=True)[1]
    print(f"{panneau.max() + 1} panneaux réellement usés, {len(yr)} photos ; "
          f"{retires.sum()} photos retirées de l'entraînement", flush=True)
    j = np.random.default_rng(3).permutation(len(x))[:a.nombre]
    sim, niveaux, _ = fabriquer(x[j], y[j], b[j], graine=11)
    choix = np.random.default_rng(0).permutation(len(xt))[:a.limite]
    tests = {"propre": (vers_torch(xt[choix]), yt[choix]),
             "use_simule": (vers_torch(fabriquer(xt[choix], yt[choix], bt[choix], graine=12)[0]), yt[choix])}
    tests["use_reel"] = (vers_torch(xr), yr)
    if a.web:  # un panneau par photo : chaque photo compte une fois
        with np.load(a.web) as w, open(a.panneaux_web) as f:
            retenus = np.isin(w["indice"], [int(l["indice"]) for l in csv.DictReader(f) if l["use"] == "1"])
            tests["use_web"] = (vers_torch(w["x"][retenus]), w["y"][retenus])
        print(f"{retenus.sum()} panneaux usés trouvés sur le web", flush=True)

    xp, yp = vers_torch(x), torch.from_numpy(y)
    modeles = Modeles(a.modeles, appareil)
    print("Itérations d'entraînement :", modeles.iterations, flush=True)
    reglages = dict(cgan={}, diffusion=dict(pas=a.pas_diffusion),
                    hybride=dict(pas=a.pas_hybride, force=a.force))
    tableau = Tableau(a.sortie / (a.nom + ("_essai" if a.limite else "") + ".csv"))
    for source in ("aucune", "simulateur", *METHODES):
        graines = [g for g in range(a.graines) if not tableau.contient(source=source, graine=g)]
        if not graines:
            continue
        if source == "aucune":  # les mêmes photos, mais propres : le nombre d'images reste égal
            images = xp[j]
        elif source == "simulateur":
            images = vers_torch(sim)
        else:
            images, _ = modeles.generer(source, xp[j], yp[j], torch.from_numpy(niveaux), graine=5, **reglages[source])
        ex, ey = torch.cat([xp, images]).to(appareil), torch.cat([yp, yp[j]]).to(appareil)
        for g in graines:
            m = entrainer(NB_CLASSES, lots(ex, ey, appareil), appareil, a.iterations, graine=g)
            if a.classifieurs:
                a.classifieurs.mkdir(parents=True, exist_ok=True)
                torch.save(m.state_dict(), a.classifieurs / f"{source}_{g}.pt")
            l = dict(source=source, graine=g)
            for nom, (tx, ty) in tests.items():
                p = predire(m, tx).softmax(1).cpu().numpy()
                juste, confiance = p.argmax(1) == ty, p[np.arange(len(ty)), ty]
                if nom == "use_reel":  # chaque panneau compte autant, quel que soit son nombre de photos
                    juste, confiance = (np.bincount(panneau, v) / np.bincount(panneau) for v in (juste, confiance))
                l[nom] = round(100 * float(juste.mean()), 3)
                l[nom + "_confiance"] = round(100 * float(confiance.mean()), 3)
            tableau.ajouter(l)
    print("Résultats :", tableau.fichier)


if __name__ == "__main__":
    main()
