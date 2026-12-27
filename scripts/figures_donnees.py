"""Figures sur les données et l'usure simulée (dossier figures/)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from panneaux.classes import NB_CLASSES, NOMS
from panneaux.donnees import masque_panneau
from panneaux.usure import TYPES, appliquer_usure, tirer_niveaux

ENCRE, DISCRET, BLEU = "#0b0b0b", "#52514e", "#2a78d6"
ETIQUETTES = dict(zip(TYPES, ("Décoloration", "Rouille", "Saleté", "Rayures")))
SORTIE = Path("figures")
plt.rcParams.update({"font.size": 10, "text.color": ENCRE, "axes.labelcolor": DISCRET,
                     "xtick.color": DISCRET, "ytick.color": DISCRET})


def montrer(ax, img):
    ax.imshow(img, interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([])
    for bord in ax.spines.values():
        bord.set_visible(False)


def enregistrer(fig, nom):
    fig.savefig(SORTIE / nom, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def nette(d, classe):
    """Photo grande, claire et contrastée, pour illustrer une classe."""
    i = np.flatnonzero((d["y_train"] == classe) & (d["cote_train"] >= 60))
    if not len(i):
        i = np.flatnonzero(d["y_train"] == classe)
    x = d["x_train"][i][:, 16:48, 16:48].astype(float)  # centre : le panneau, sans le ciel
    return i[np.argmax(x.std((1, 2, 3)) - 0.5 * np.abs(x.mean((1, 2, 3)) - 130))]


def niveaux_usure(d):
    img = nette(d, 14)
    x, m = d["x_train"][img], masque_panneau(14, d["boite_train"][img])
    echelle = (0, .25, .5, .75, 1)
    fig, axes = plt.subplots(5, 5, figsize=(7.5, 7.7), gridspec_kw=dict(wspace=.06, hspace=.06))
    vecteurs = list(np.eye(4)) + [np.ones(4)]
    for li, (v, nom) in enumerate(zip(vecteurs, [*ETIQUETTES.values(), "Les quatre"])):
        for co, s in enumerate(echelle):
            montrer(axes[li, co], appliquer_usure(x, m, v * s, graine=7))
            if li == 0:
                axes[0, co].set_title(f"niveau {s:g}".replace(".", ","), fontsize=10)
        axes[li, 0].set_ylabel(nom, color=ENCRE)
    enregistrer(fig, "usure_niveaux.png")


def exemples_uses(d):
    rng = np.random.default_rng(4)
    classes = (1, 9, 12, 13, 14, 17, 18, 25, 35, 40)
    fig, axes = plt.subplots(3, 10, figsize=(12, 3.8), gridspec_kw=dict(wspace=.05, hspace=.05))
    for co, c in enumerate(classes):
        i = nette(d, c)
        m = masque_panneau(c, d["boite_train"][i])
        montrer(axes[0, co], d["x_train"][i])
        for li in (1, 2):
            n = np.zeros(4)
            while not n.any():
                n = tirer_niveaux(rng)
            montrer(axes[li, co], appliquer_usure(d["x_train"][i], m, n, int(rng.integers(1e6))))
    for li, t in enumerate(("Original", "Usé (1)", "Usé (2)")):
        axes[li, 0].set_ylabel(t, color=ENCRE)
    enregistrer(fig, "exemples_uses.png")


def repartition(d):
    n = np.bincount(d["y_train"], minlength=NB_CLASSES)
    ordre = np.argsort(n)
    fig, ax = plt.subplots(figsize=(7, 8.5))
    ax.barh(range(NB_CLASSES), n[ordre], color=BLEU, height=.7)
    ax.set_yticks(range(NB_CLASSES), [NOMS[c] for c in ordre], fontsize=8)
    ax.set_ylim(-.7, NB_CLASSES - .3)
    ax.set_xlabel("Images d'entraînement et de validation")
    ax.grid(axis="x", color="#e1e0d9", lw=.8); ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(length=0)
    for p in (0, NB_CLASSES - 1):
        ax.text(n[ordre[p]] + 20, p, str(n[ordre[p]]), va="center", fontsize=8)
    enregistrer(fig, "repartition_classes.png")


if __name__ == "__main__":
    SORTIE.mkdir(exist_ok=True)
    # Tout charger une fois : un .npz relit le disque à chaque accès.
    with np.load("data/gtsrb64.npz") as f:
        d = {k: f[k] for k in ("x_train", "y_train", "boite_train", "cote_train")}
    niveaux_usure(d); exemples_uses(d); repartition(d)
