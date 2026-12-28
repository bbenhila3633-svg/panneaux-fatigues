import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from choisir_reglages import choisir
from evaluer import lire_essais
from panneaux.mesures import Tableau


def test_tableau_reprend_apres_une_coupure(tmp_path):
    f = tmp_path / "t.csv"
    Tableau(f).ajouter(dict(methode="hybride", force=0.2, graine=0, fid=6.1))
    t = Tableau(f)
    assert t.contient(methode="hybride", force=0.2, graine=0)
    assert not t.contient(methode="hybride", force=0.2, graine=1)
    t.ajouter(dict(methode="hybride", force=0.2, graine=1, fid=6.2))
    assert len(Tableau(f).lignes) == 2 and f.read_text().count("methode") == 1


def test_choix_et_essais():
    l = [dict(methode="hybride", pas="15", force="0.2", fid="6.09"),
         dict(methode="hybride", pas="15", force="0.1", fid="10.2"),
         dict(methode="hybride", pas="5", force="0.4", fid="1.0"),
         dict(methode="diffusion", pas="50", force="", fid="0.5")]
    assert choisir(l) == "--pas-diffusion 50 --pas-hybride 15 --force 0.2"
    assert lire_essais("diffusion:100,hybride:15:0.1,cgan") == [
        ("diffusion", dict(pas=100)), ("hybride", dict(pas=15, force=0.1)), ("cgan", {})]
