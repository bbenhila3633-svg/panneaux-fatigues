"""Réponses de chaque classifieur sur chaque panneau du web (usé ou non), pour comprendre les erreurs.

    python scripts/analyser_web.py --web data/web64.npz --classifieurs classifieurs --sortie resultats

Les classifieurs sont ceux de utilite.py (option --classifieurs). Aucun entraînement : un processeur suffit.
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
from panneaux.juges import predire, reseau


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--web", type=Path, default=Path("data/web64.npz"))
    p.add_argument("--classifieurs", type=Path, required=True)
    p.add_argument("--sortie", type=Path, default=Path("resultats"))
    a = p.parse_args()
    with np.load(a.web) as d:
        x, y, indice = vers_torch(d["x"]), d["y"], d["indice"]
    fichiers = sorted(a.classifieurs.glob("*_*.pt"))
    with open(a.sortie / "predictions_web.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "graine", "indice", "classe", "reponse", "confiance_reponse", "confiance_classe"])
        for fichier in fichiers:
            source, graine = fichier.stem.rsplit("_", 1)
            m = reseau(3, NB_CLASSES)
            m.load_state_dict(torch.load(fichier, map_location="cpu", weights_only=True))
            q = predire(m.eval(), x).softmax(1).cpu().numpy()
            r = q.argmax(1)
            for k in range(len(y)):
                w.writerow([source, graine, indice[k], y[k], r[k], round(float(q[k, r[k]]), 4), round(float(q[k, y[k]]), 4)])
    print(f"{len(fichiers)} classifieurs, {len(y)} panneaux :", a.sortie / "predictions_web.csv")


if __name__ == "__main__":
    main()
