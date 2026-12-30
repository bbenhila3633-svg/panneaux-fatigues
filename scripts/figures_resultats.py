"""Figures des résultats finaux, d'après resultats/ (comparaison.png et utilite.png)."""
import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

BLEU, ENCRE, DISCRET = "#2a78d6", "#0b0b0b", "#52514e"


def comparaison():
    img = plt.imread("resultats/test.png")[..., :3]
    lignes, cols = (img.shape[0] - 2) // 66, (img.shape[1] - 2) // 66
    noms = ("Panneau propre", "Simulateur", "CGAN", "Diffusion", "Hybride")
    fig, axes = plt.subplots(lignes, cols, figsize=(cols * .95 + .8, lignes * .95),
                             gridspec_kw=dict(wspace=.05, hspace=.05))
    for l in range(lignes):
        for c in range(cols):
            y, x = 2 + 66 * l, 2 + 66 * c
            axes[l, c].imshow(img[y:y + 64, x:x + 64], interpolation="lanczos")
            axes[l, c].set_xticks([]); axes[l, c].set_yticks([])
            axes[l, c].spines[:].set_visible(False)
        axes[l, 0].set_ylabel(noms[l], rotation=0, ha="right", va="center", fontsize=10, color=ENCRE)
    fig.savefig("figures/comparaison.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def utilite():
    d = defaultdict(lambda: defaultdict(list))
    with open("resultats/utilite.csv") as f:
        for l in csv.DictReader(f):
            for m in ("use_simule", "use_reel"):
                d[m][l["source"]].append(float(l[m]))
    noms = dict(aucune="Aucun panneau usé", simulateur="Simulateur", cgan="CGAN",
                diffusion="Diffusion", hybride="Hybride")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True, layout="constrained")
    for ax, m, titre in zip(axes, ("use_simule", "use_reel"),
                            ("Usure simulée (12 630)", "Usure réelle, GTSRB (43)")):
        for y, s in enumerate(noms):
            v = d[m][s]
            ax.plot(v, [y] * len(v), "o", color=BLEU, ms=7, alpha=.45, markeredgewidth=0)
            ax.plot([np.mean(v)] * 2, [y - .28, y + .28], color=ENCRE, lw=2, solid_capstyle="round")
            ax.annotate(f"{np.mean(v):.1f} %".replace(".", ","), (100.3, y), va="center", fontsize=9.5,
                        color=ENCRE, annotation_clip=False)
        ax.set_xlim(88, 100)
        ax.set_title(titre, loc="left", fontsize=10.5, color=ENCRE)
        ax.set_xlabel("Panneaux bien reconnus", color=DISCRET)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} %"))
        ax.set_xticks(range(88, 101, 4))
        ax.grid(axis="x", color="#e1e0d9", lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=DISCRET)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
    axes[0].set_yticks(range(len(noms)), noms.values(), color=ENCRE)
    axes[0].invert_yaxis()
    fig.supylabel("Panneaux usés ajoutés\nà l'entraînement", fontsize=9.5, color=DISCRET)
    fig.savefig("figures/utilite.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    comparaison()
    utilite()
