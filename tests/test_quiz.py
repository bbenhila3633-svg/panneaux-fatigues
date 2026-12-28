import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from creer_quiz import voisins
from panneaux.classes import NB_CLASSES


def test_mauvaises_reponses():
    for c in range(NB_CLASSES):
        assert len(voisins(c)) >= 3 and c not in voisins(c)
    assert 14 not in voisins(11)  # pas de stop parmi les réponses d'un panneau triangulaire
