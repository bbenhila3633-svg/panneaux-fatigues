"""Qualité et temps de calcul des trois modèles sur la validation (figures/compromis.png)."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

BLEU, ORANGE, VERT, ENCRE, DISCRET = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e"


def main():
    lignes = []
    for f in ("resultats/val.csv", "resultats/val_complement.csv"):
        if Path(f).exists():
            with open(f) as g:
                lignes += list(csv.DictReader(g))
    pts = lambda m: sorted((float(l["ms_par_image"]), float(l["fid"]), l) for l in lignes if l["methode"] == m)
    plancher = next(float(l["fid"]) for l in lignes if l["methode"] == "simulateur")
    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    # Hybride : la meilleure force pour chaque nombre d'étapes.
    meilleurs = {}
    for t, f, l in pts("hybride"):
        if l["pas"] not in meilleurs or f < meilleurs[l["pas"]][1]:
            meilleurs[l["pas"]] = (t, f, l)
    series = (("CGAN", VERT, pts("cgan"), (10, 0), "left"),
              ("Diffusion", ORANGE, pts("diffusion"), (0, 9), "center"),
              ("Hybride", BLEU, sorted(meilleurs.values(), key=lambda p: p[0]), (0, -19), "center"))
    for nom, couleur, p, decalage, ha in series:
        ax.plot([a for a, *_ in p], [b for _, b, _ in p], "-o", color=couleur, lw=2, ms=8,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        for t, f, l in p:
            texte = nom if nom == "CGAN" else l["pas"]
            ax.annotate(texte, (t, f), xytext=decalage, textcoords="offset points", ha=ha,
                        va="center" if nom == "CGAN" else "bottom", fontsize=9,
                        color=ENCRE, fontweight="bold" if nom == "CGAN" else "normal")
        if nom != "CGAN":
            t, f, _ = p[0]
            ax.annotate(nom, (t, f), xytext=(-9, 0) if nom == "Hybride" else (0, 28), textcoords="offset points",
                        ha="right" if nom == "Hybride" else "center", va="center", fontsize=10, fontweight="bold", color=ENCRE)
    ax.axhline(plancher, color=DISCRET, lw=1, ls=(0, (4, 4)))
    ax.text(0.8, plancher - .25, "Simulateur : meilleur score possible", fontsize=9, color=DISCRET, va="top")
    ax.set_xscale("log")
    ax.set_xlim(0.7, 300)
    ax.set_ylim(0, 17.5)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Temps par image, en millisecondes (échelle logarithmique)", color=DISCRET)
    ax.set_title("FID sur la validation, plus bas = plus réaliste (chiffres : nombre d'étapes)", loc="left", fontsize=10.5, color=ENCRE)
    ax.grid(axis="y", color="#e1e0d9", lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=DISCRET, which="both")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    fig.savefig("figures/compromis.png", dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
