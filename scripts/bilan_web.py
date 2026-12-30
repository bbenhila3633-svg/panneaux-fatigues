"""Bilan du test sur les panneaux du web : taux, incertitude et figure (figures/web_exemples.png).

    python scripts/bilan_web.py     # lit resultats/predictions_web.csv, écrit par analyser_web.py

L'intervalle à 95 % de l'écart avec « aucune » vient d'un bootstrap : on retire au hasard, avec remise,
des panneaux (les mêmes pour les deux sources) et des entraînements.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

SOURCES = ("aucune", "simulateur", "cgan", "diffusion", "hybride")
# Panneaux montrés : indice dans annotations/photos_web.csv.
EXEMPLES = (23, 10, 44, 59, 60, 12, 4, 40)


def lire(dossier=Path(".")):
    """juste[source, entraînement, panneau], et avis commun : 1 usé, 0 pas usé, -1 désaccord."""
    with open(dossier / "resultats/predictions_web.csv") as f:
        lignes = list(csv.DictReader(f))
    juste = np.zeros((len(SOURCES), 3, 1 + max(int(l["indice"]) for l in lignes)))
    for l in lignes:
        juste[SOURCES.index(l["source"]), int(l["graine"]), int(l["indice"])] = l["classe"] == l["reponse"]
    avis = np.full(juste.shape[2], -1)
    with open(dossier / "annotations/panneaux_web.csv") as f:
        for l in csv.DictReader(f):
            avis[int(l["indice"])] = int(l["use"])
    return juste, avis


def intervalle(a, b, tirages=20_000, graine=0):
    """a, b : (entraînement, panneau). Intervalle à 95 % de l'écart a - b, en points."""
    rng, (g, n) = np.random.default_rng(graine), a.shape
    ecarts = np.empty(tirages)
    for t in range(tirages):
        p = rng.integers(0, n, n)
        ecarts[t] = a[rng.integers(0, g, g)][:, p].mean() - b[rng.integers(0, g, g)][:, p].mean()
    return 100 * np.percentile(ecarts, (2.5, 97.5))


def figure(juste):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load("data/web64.npz") as d:
        images = d["x"]
    fig, axes = plt.subplots(1, len(EXEMPLES), figsize=(10, 1.65), gridspec_kw=dict(wspace=.06))
    for ax, i in zip(axes, EXEMPLES):
        ax.imshow(images[i], interpolation="lanczos")
        ax.set_xticks([]), ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_xlabel(f"{juste[:, :, i].sum():.0f} / 15", fontsize=12, color="#0b0b0b")
    fig.savefig("figures/web_exemples.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    juste, avis = lire()
    print(f"{(avis == 1).sum()} usés, {(avis == 0).sum()} pas usés, {(avis < 0).sum()} désaccords")
    uses = juste[:, :, avis == 1]
    for k, s in enumerate(SOURCES):
        t = 100 * uses[k].mean(1)
        ligne = f"{s:11} usés {t.mean():.1f} ± {t.std(ddof=1):.1f} % | pas usés {100 * juste[k][:, avis == 0].mean():.1f} %"
        if k:
            b, h = intervalle(uses[k], uses[0])
            ligne += f" | écart {t.mean() - 100 * uses[0].mean():+.1f} points [{b:+.1f} ; {h:+.1f}]"
        print(ligne)
    figure(juste)


if __name__ == "__main__":
    main()
