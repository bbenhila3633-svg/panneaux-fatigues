"""Courbes d'apprentissage, d'après les journaux de resultats/entrainement/.

Les journaux sont les fichiers journal.csv écrits par entrainer.py.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

BLEU, ORANGE, ENCRE, DISCRET = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
JOURNAUX, SORTIE = Path("resultats/entrainement"), Path("figures")
plt.rcParams.update({"font.size": 10, "text.color": ENCRE, "axes.labelcolor": DISCRET,
                     "xtick.color": DISCRET, "ytick.color": DISCRET, "axes.edgecolor": "#c3c2b7"})


def lire(nom):
    with open(JOURNAUX / f"{nom}.csv") as f:
        lignes = list(csv.DictReader(f))
    return {c: [float(l[c]) for l in lignes] for c in lignes[0]}


def tracer(ax, x, series, titre):
    """series : (valeurs, couleur, nom, position du nom au-dessus ou en dessous)."""
    for y, couleur, nom, dessus in series:
        ax.plot(x, y, color=couleur, lw=2, solid_capstyle="round")
        ax.plot(x[-1], y[-1], "o", color=couleur, ms=5)
        if nom:
            k = len(x) // 2
            ax.annotate(nom, (x[k], y[k]), xytext=(0, 9 if dessus else -9), textcoords="offset points",
                        ha="center", va="bottom" if dessus else "top", color=ENCRE, fontsize=9)
    ax.set_title(titre, fontsize=10.5, loc="left", color=ENCRE)
    ax.set_xlabel("Itérations (milliers)")
    ax.set_xlim(0, None)
    ax.xaxis.set_major_locator(MaxNLocator(steps=[2, 4, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.grid(axis="y", color="#e1e0d9", lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)


def enregistrer(fig, nom):
    fig.savefig(SORTIE / nom, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    c, d = lire("cgan"), lire("diffusion")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    tracer(axes[0], c["iteration"], [(c["l1"], BLEU, None, True)], "Écart L1 avec l'usure de référence")
    tracer(axes[1], c["iteration"], [(c["niveaux_faux"], BLEU, None, True)], "Erreur sur les niveaux d'usure (MSE)")
    tracer(axes[2], c["iteration"], [(c["diversite"], BLEU, "CGAN", True),
                                     (c["diversite_attendue"], ORANGE, "attendue", True)],
           "Écart entre deux tirages")
    for ax in axes:
        ax.set_ylim(0, 1.08 * ax.get_ylim()[1])
    enregistrer(fig, "courbes_cgan.png")

    fig, ax = plt.subplots(figsize=(6.2, 3.6), layout="constrained")
    tracer(ax, d["iteration"], [(d["perte"], BLEU, "entraînement", True),
                                (d["perte_val"], ORANGE, "validation", False)],
           "Erreur quadratique de la diffusion (échelle logarithmique)")
    ax.set_yscale("log")
    ax.set_yticks([0.01, 0.02, 0.05, 0.1, 0.2])
    ax.set_ylim(0.005, 0.25)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.tick_params(which="minor", length=0)
    enregistrer(fig, "courbes_diffusion.png")


if __name__ == "__main__":
    main()
