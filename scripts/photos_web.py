"""Prépare les photos de panneaux usés trouvées sur Wikimedia Commons (test sur de vrais panneaux).

    python scripts/photos_web.py     # crée data/web64.npz et data/annotation_web.html

La liste annotations/photos_web.csv donne, pour chaque panneau, sa classe, son cadre (en fraction
de la photo), sa page source, son auteur et sa licence. Les photos ne sont pas dans le dépôt : elles
sont téléchargées une par une, avec une pause, comme le demande Wikimedia.
"""
import argparse
import base64
import csv
import io
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageOps

from page_annotation import PAGE
from panneaux.classes import NOMS
from panneaux.donnees import recadrer

AGENT = "panneaux-fatigues/1.0 (https://github.com/bbenhila3633-svg/panneaux-fatigues) python-urllib"


def lire(fichier):
    with open(fichier, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _ouvrir(url):
    for _ in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(int(e.headers.get("Retry-After") or 60) + 5)
    raise SystemExit("Wikimedia limite les téléchargements : relancer plus tard, les photos déjà reçues sont gardées.")


def telecharger(lignes, dossier, pause=4):
    dossier.mkdir(parents=True, exist_ok=True)
    for l in {l["photo"]: l for l in lignes}.values():
        f = dossier / (l["photo"] + ".jpg")
        if f.exists():
            continue
        q = dict(action="query", format="json", formatversion=2, prop="imageinfo", iiprop="url",
                 iiurlwidth=l["largeur"], titles=l["titre"])
        r = json.loads(_ouvrir("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(q)))
        f.write_bytes(_ouvrir(r["query"]["pages"][0]["imageinfo"][0]["thumburl"]))
        time.sleep(pause)


def cadre(image, l):
    """Cadre du panneau en pixels : x1, y1, x2, y2."""
    return [float(l[c]) * t for c, t in zip(("x1", "y1", "x2", "y2"), image.size * 2)]


def vignette(image, roi, cote=400):
    """Panneau avec une marge, pour l'annotation."""
    m = 0.1 * max(roi[2] - roi[0], roi[3] - roi[1])
    v = image.crop([round(max(0, roi[0] - m)), round(max(0, roi[1] - m)),
                    round(min(image.width, roi[2] + m)), round(min(image.height, roi[3] + m))])
    v = ImageOps.pad(v, (cote, cote), Image.LANCZOS, color="#eeeeee")
    t = io.BytesIO()
    v.save(t, "JPEG", quality=88)
    return base64.b64encode(t.getvalue()).decode()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--liste", type=Path, default=Path("annotations/photos_web.csv"))
    p.add_argument("--photos", type=Path, default=Path("data/photos_web"))
    p.add_argument("--dossier", type=Path, default=Path("data"))
    a = p.parse_args()
    lignes = lire(a.liste)
    telecharger(lignes, a.photos)

    x, D = [], []
    for l in lignes:
        with Image.open(a.photos / (l["photo"] + ".jpg")) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        roi = cadre(im, l)
        x.append(recadrer(im, roi)[0])
        D.append(dict(p="web", i=int(l["indice"]), c=NOMS[int(l["classe"])], b=vignette(im, roi)))
    np.savez_compressed(a.dossier / "web64.npz", x=np.stack(x), y=np.array([int(l["classe"]) for l in lignes]),
                        indice=np.array([int(l["indice"]) for l in lignes]))
    # Ordre mélangé : les panneaux d'un même pays ne se suivent pas.
    D = [D[i] for i in np.random.default_rng(0).permutation(len(D))]
    credits = "".join(f"<li>{l['titre'][5:]}, {l['auteur']}, {l['licence']}</li>" for l in lignes)
    page = (PAGE.replace("annotation-panneaux-v1", "annotation-web-v1").replace("data:image/png", "data:image/jpeg")
            .replace("a.download='annotation_'", "a.download='annotation_web_'")
            .replace("Répondez seul,", "Si le nom écrit sous la photo ne correspond pas au panneau, "
                     "répondez « Impossible à dire ». Répondez seul,")
            .replace("</main>", f"<details><summary>Sources des photos (Wikimedia Commons, recadrées)</summary>"
                                f"<ul>{credits}</ul></details></main>")
            .replace("__DONNEES__", json.dumps(D, ensure_ascii=False)))
    (a.dossier / "annotation_web.html").write_text(page, encoding="utf-8")
    print(len(D), "panneaux :", a.dossier / "annotation_web.html")


if __name__ == "__main__":
    main()
