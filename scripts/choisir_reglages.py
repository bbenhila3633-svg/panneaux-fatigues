"""Choisit les réglages finaux d'après la validation, selon une règle fixée avant le test.

- Diffusion : 50 étapes. L'essai à 100 étapes sert à juger ce que ce choix fait perdre.
- Hybride : 15 étapes, et la force qui donne le plus petit FID.

    python scripts/choisir_reglages.py resultats/val.csv resultats/val_complement.csv
"""
import csv
import sys


def choisir(lignes):
    candidats = [l for l in lignes if l["methode"] == "hybride" and l["pas"] == "15"]
    force = min(candidats, key=lambda l: float(l["fid"]))["force"]
    return f"--pas-diffusion 50 --pas-hybride 15 --force {force}"


if __name__ == "__main__":
    toutes = []
    for fichier in sys.argv[1:]:
        with open(fichier) as f:
            toutes += list(csv.DictReader(f))
    print(choisir(toutes))
