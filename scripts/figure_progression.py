"""Usure croissante générée par le modèle hybride, d'après les images de quiz/quiz.html."""
import base64
import io
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

CLASSES = (0, 14, 16, 22, 27, 29, 33, 35)

if __name__ == "__main__":
    texte = Path("quiz/quiz.html").read_text(encoding="utf-8")
    d = json.loads(re.search(r"const D=(\{.*\});", texte).group(1))
    if d["id"] != "hybride":
        raise SystemExit("quiz.html ne contient pas les images du modèle hybride.")
    panneaux = [next(p for p in d["panneaux"] if p["classe"] == c) for c in CLASSES]
    fig, axes = plt.subplots(len(panneaux), 6, figsize=(6.6, 8.6), gridspec_kw=dict(wspace=.04, hspace=.04))
    for ligne, p in zip(axes, panneaux):
        for ax, image in zip(ligne, p["images"]):
            ax.imshow(Image.open(io.BytesIO(base64.b64decode(image.split(",")[1]))))
            ax.axis("off")
    for ax, titre in zip(axes[0], ("propre", "0,2", "0,4", "0,6", "0,8", "1")):
        ax.set_title(titre, fontsize=10, color="#0b0b0b")
    fig.savefig("figures/progression.png", dpi=170, bbox_inches="tight", facecolor="white")
