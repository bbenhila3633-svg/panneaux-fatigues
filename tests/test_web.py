import csv
import sys
from pathlib import Path

import numpy as np
import pytest

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "scripts"))
from bilan_web import SOURCES, intervalle, lire


def test_le_detail_redonne_les_taux_du_tableau():
    juste, avis = lire(RACINE)
    with open(RACINE / "resultats/utilite_web.csv") as f:
        for l in csv.DictReader(f):
            taux = 100 * juste[SOURCES.index(l["source"]), int(l["graine"]), avis == 1].mean()
            assert taux == pytest.approx(float(l["use_web"]), abs=1e-3)


def test_intervalle():
    a, b = np.ones((3, 20)), np.zeros((3, 20))
    assert intervalle(a, b, 200).tolist() == [100, 100]
    r = np.random.default_rng(0).integers(0, 2, (3, 40)).astype(float)
    bas, haut = intervalle(r, r, 500)
    assert bas < 0 < haut
