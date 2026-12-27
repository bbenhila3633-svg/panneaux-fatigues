"""Télécharge GTSRB depuis le site officiel et crée data/gtsrb64.npz."""
import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panneaux.donnees import ARCHIVES, preparer

SOURCE = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zips", type=Path, default=Path("data/zips"))
    p.add_argument("--sortie", type=Path, default=Path("data/gtsrb64.npz"))
    a = p.parse_args()
    a.zips.mkdir(parents=True, exist_ok=True)
    for nom in ARCHIVES.values():
        if not (a.zips / nom).exists():
            print("Téléchargement :", nom, flush=True)
            partiel = a.zips / (nom + ".partiel")
            urllib.request.urlretrieve(SOURCE + nom, partiel)
            partiel.rename(a.zips / nom)
    d = preparer(a.zips, a.sortie)
    print(f"train {(~d['val']).sum()} | val {d['val'].sum()} | test {len(d['y_test'])}")
