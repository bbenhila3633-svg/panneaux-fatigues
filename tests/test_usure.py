import numpy as np
import pytest

from panneaux.classes import NB_CLASSES, NOMS, forme
from panneaux.donnees import masque_panneau, separer_par_piste
from panneaux.usure import TYPES, appliquer_usure, tirer_niveaux

BOITE = (5, 5, 59, 59)


@pytest.fixture
def panneau():
    rng = np.random.default_rng(1)
    img = np.full((64, 64, 3), 200, np.uint8)
    img[:20] = (190, 30, 30)
    return np.clip(img + rng.integers(-8, 8, img.shape), 0, 255).astype(np.uint8)


def niveaux(i, s):
    return np.eye(len(TYPES))[i] * s


def test_niveau_zero_ne_change_rien(panneau):
    assert np.array_equal(appliquer_usure(panneau, masque_panneau(1, BOITE), np.zeros(4)), panneau)


@pytest.mark.parametrize("i", range(len(TYPES)))
def test_usure_croissante_et_reproductible(panneau, i):
    m = masque_panneau(1, BOITE)
    ecarts = []
    for s in (0.1, 0.4, 0.7, 1.0):
        u = appliquer_usure(panneau, m, niveaux(i, s), graine=3)
        assert np.array_equal(u, appliquer_usure(panneau, m, niveaux(i, s), graine=3))
        ecarts.append(np.abs(u.astype(int) - panneau).mean())
    assert ecarts[0] > 0 and all(a < b for a, b in zip(ecarts, ecarts[1:]))


@pytest.mark.parametrize("classe", [1, 12, 13, 14, 18])
def test_le_fond_reste_intact(panneau, classe):
    m = masque_panneau(classe, BOITE)
    u = appliquer_usure(panneau, m, np.ones(4))
    assert np.array_equal(u[m == 0], panneau[m == 0])
    assert (u[m == 1] != panneau[m == 1]).any()


def test_niveaux_invalides(panneau):
    with pytest.raises(ValueError):
        appliquer_usure(panneau, masque_panneau(1, BOITE), [2, 0, 0, 0])


def test_aucune_piste_partagee():
    y = np.repeat(np.arange(3), 300)
    piste = np.tile(np.repeat(np.arange(10), 30), 3)
    val = separer_par_piste(y, piste)
    assert not set(zip(y[val], piste[val])) & set(zip(y[~val], piste[~val]))
    assert set(y[val]) == {0, 1, 2}


def test_tirage_et_classes():
    rng = np.random.default_rng(0)
    t = np.stack([tirer_niveaux(rng) for _ in range(500)])
    assert t.min() == 0 and t.max() <= 1 and (t > 0).sum(1).max() == 3
    assert NB_CLASSES == 43 and len(set(NOMS)) == 43
    assert forme(13) == "triangle_inverse"
