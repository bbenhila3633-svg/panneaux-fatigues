"""Compare CGAN, diffusion et hybride.

1. Sur la validation, pour choisir les réglages de la diffusion et de l'hybride :
       python scripts/evaluer.py val
2. Une seule fois sur le test, avec les réglages choisis :
       python scripts/evaluer.py test --pas-diffusion 50 --pas-hybride 15 --force 0.5

Repères : « simulateur » rejoue l'usure de référence avec un autre hasard (meilleur score
possible) ; « propre » laisse le panneau intact (ce qu'il faut battre).
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torchvision.utils import save_image

from panneaux.donnees import masque_panneau
from panneaux.generation import Modeles
from panneaux.juges import juges, predire
from panneaux.mesures import Inception, fid, kid
from panneaux.paires import fabriquer, simuler
from panneaux.usure import tirer_niveaux

vers_torch = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(0, 3, 1, 2)))


def preparer(donnees, partie, limite):
    with np.load(donnees) as d:
        if partie == "test":
            x, y, b = d["x_test"], d["y_test"], d["boite_test"]
        else:
            x, y, b = (d[k][d["val"]] for k in ("x_train", "y_train", "boite_train"))
        jx, jy, jb = (d[k][~d["val"]] for k in ("x_train", "y_train", "boite_train"))
    choix = np.random.default_rng(0).permutation(len(x))[:limite]
    x, y, b = x[choix], y[choix], b[choix]
    rng = np.random.default_rng(2027)
    niveaux = np.stack([tirer_niveaux(rng) for _ in x])
    if limite:
        jx, jy, jb = (a[np.random.default_rng(1).permutation(len(jx))[:4 * limite]] for a in (jx, jy, jb))
    return dict(x=vers_torch(x), y=torch.from_numpy(y), n=torch.from_numpy(niveaux),
                ref=vers_torch(simuler(x, y, b, niveaux, 101)),
                sim=vers_torch(simuler(x, y, b, niveaux, 102)),
                masque=torch.from_numpy(np.stack([masque_panneau(c, k) for c, k in zip(y, b)])),
                jx=jx, jy=jy, jb=jb)


def mesurer(d, image, autre, js, inception, f_ref):
    """autre : deuxième tirage avec la même condition, pour mesurer la diversité."""
    f = inception(image)
    m, ecart = d["masque"], lambda a, b: (a.float() - b.float()).abs().mean(1) / 255
    fond = m == 0
    use = d["n"].sum(1) > 0
    classe = predire(js["reconnaisseur"], image).argmax(1).cpu()
    jauge = predire(js["jauge"], image, d["x"]).sigmoid().cpu()
    return dict(fid=fid(f, f_ref), kid_x1000=1000 * kid(f, f_ref),
                classe_reconnue=100 * float((classe == d["y"]).float().mean()),
                erreur_niveaux=float((jauge - d["n"]).abs().mean()),
                diversite=100 * float((ecart(image, autre) * m)[use].sum() / m[use].sum()),
                fond_modifie=100 * float(ecart(image, d["x"])[fond].mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("partie", choices=("val", "test"))
    p.add_argument("--donnees", default="data/gtsrb64.npz")
    p.add_argument("--modeles", type=Path, default=Path("checkpoints"))
    p.add_argument("--sortie", type=Path, default=Path("resultats"))
    p.add_argument("--pas-diffusion", type=int)
    p.add_argument("--pas-hybride", type=int)
    p.add_argument("--force", type=float)
    p.add_argument("--graines", type=int, help="répétitions (1 sur val, 3 sur test)")
    p.add_argument("--limite", type=int, help="nombre d'images, pour un essai rapide")
    p.add_argument("--iterations-juges", type=int, default=3000)
    a = p.parse_args()
    reglages = (a.pas_diffusion, a.pas_hybride, a.force)
    if a.partie == "test" and None in reglages:
        raise SystemExit("Choisissez d'abord les réglages sur la validation, puis indiquez-les ici.")
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    a.sortie.mkdir(parents=True, exist_ok=True)

    modeles = Modeles(a.modeles, appareil)
    print("Itérations d'entraînement :", modeles.iterations, flush=True)
    d = preparer(a.donnees, a.partie, a.limite)
    use, niveaux, _ = fabriquer(d["jx"], d["jy"], d["jb"], graine=7)
    js = juges(vers_torch(d.pop("jx")), torch.from_numpy(d.pop("jy")), vers_torch(use),
               torch.from_numpy(niveaux), appareil,
               None if a.limite else a.modeles / "juges", a.iterations_juges)
    inception = Inception(appareil)
    f_ref = inception(d["ref"])

    if a.partie == "test":
        essais = [("cgan", {}), ("diffusion", dict(pas=a.pas_diffusion)),
                  ("hybride", dict(pas=a.pas_hybride, force=a.force))]
    else:
        essais = [("cgan", {})] + [("diffusion", dict(pas=k)) for k in (10, 25, 50)]
        essais += [("hybride", dict(pas=k, force=f)) for f in (0.2, 0.4, 0.6, 0.8) for k in (5, 15)]
    repetitions = a.graines or (3 if a.partie == "test" else 1)

    lignes, grille, montre = [], [d["x"], d["ref"]], torch.arange(min(12, len(d["x"])))
    def noter(methode, r, mesures, ms, k):
        l = dict(methode=methode, pas=r.get("pas", ""), force=r.get("force", ""), graine=k)
        l |= {c: round(v, 4) for c, v in mesures.items()} | dict(ms_par_image=round(ms, 3) if ms else "")
        lignes.append(l)
        print(l, flush=True)

    noter("propre", {}, mesurer(d, d["x"], d["x"], js, inception, f_ref), None, 0)
    noter("simulateur", {}, mesurer(d, d["sim"], d["ref"], js, inception, f_ref), None, 0)
    for methode, r in essais:
        # Au moins deux tirages : la diversité compare un tirage au suivant.
        tirages = [modeles.generer(methode, d["x"], d["y"], d["n"], graine=k, **r)
                   for k in range(max(2, repetitions))]
        for k, (image, ms) in enumerate(tirages[:repetitions]):
            autre = tirages[(k + 1) % len(tirages)][0]
            noter(methode, r, mesurer(d, image, autre, js, inception, f_ref), ms, k)
        grille.append(tirages[0][0])
    nom = f"{a.partie}_essai" if a.limite else a.partie
    with open(a.sortie / f"{nom}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, lignes[0])
        w.writeheader()
        w.writerows(lignes)
    save_image(torch.cat([g[montre] for g in grille]).float() / 255, a.sortie / f"{nom}.png", nrow=len(montre))
    print("Résultats :", a.sortie / f"{nom}.csv")


if __name__ == "__main__":
    main()
