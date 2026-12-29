import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np

from page_annotation import fusionner
from reperer_uses import varier


def ecrire(f, avis):
    f.write_text("partie,indice,use\n" + "\n".join(f"test,{i},{v}" for i, v in enumerate(avis)))
    return f


def test_fusion_et_kappa(tmp_path):
    a = ecrire(tmp_path / "a.csv", "1100x")
    b = ecrire(tmp_path / "b.csv", "1000x")
    accord, kappa = fusionner(a, b, tmp_path)
    # accord 4/5 ; hasard = 0,4 x 0,2 + 0,4 x 0,6 + 0,2 x 0,2 = 0,36
    assert accord == pytest.approx(0.8) and kappa == pytest.approx((0.8 - 0.36) / 0.64)
    garde = list(csv.DictReader(open(tmp_path / "uses_reels.csv")))
    assert [l["indice"] for l in garde] == ["0", "2", "3"]  # désaccord et « impossible » écartés


def test_l_avis_vaut_pour_toutes_les_photos(tmp_path):
    a = ecrire(tmp_path / "a.csv", "10")
    c = tmp_path / "c.csv"
    c.write_text("partie,indice,photos\ntest,0,0 7 9\ntest,1,1\n")
    fusionner(a, a, tmp_path, c)
    lignes = [tuple(l.values()) for l in csv.DictReader(open(tmp_path / "uses_reels.csv"))]
    assert lignes == [("0", "1", "0"), ("7", "1", "0"), ("9", "1", "0"), ("1", "0", "1")]


def test_limite_des_doublons():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 200, (3, 16, 16, 3)).repeat(4, 1).repeat(4, 2).astype(float)
    x = base[[0, 0, 1, 0, 2, 0]] + rng.normal(0, 5, (6, 64, 64, 3))
    assert varier(x, np.ones(6, int), maxi=2) == [0, 1, 2, 4]


def test_fusion_des_photos_web(tmp_path):
    a = tmp_path / "a.csv"
    a.write_text("partie,indice,use\nweb,4,1\nweb,7,0\nweb,9,x\n")
    fusionner(a, a, tmp_path)
    lignes = [(l["indice"], l["use"]) for l in csv.DictReader(open(tmp_path / "panneaux_web.csv"))]
    assert lignes == [("4", "1"), ("7", "0")] and not (tmp_path / "uses_reels.csv").exists()


def test_liste_des_photos_web():
    liste = list(csv.DictReader(open(Path(__file__).parents[1] / "annotations/photos_web.csv", encoding="utf-8")))
    assert [int(l["indice"]) for l in liste] == list(range(len(liste)))
    for l in liste:
        assert 0 <= int(l["classe"]) < 43 and l["auteur"] and l["licence"] and l["source"].startswith("https://")
        assert 0 <= float(l["x1"]) < float(l["x2"]) <= 1 and 0 <= float(l["y1"]) < float(l["y2"]) <= 1
