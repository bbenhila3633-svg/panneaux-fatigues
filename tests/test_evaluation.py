import numpy as np
import pytest
import torch

from panneaux.juges import normaliser, reseau, secouer
from panneaux.mesures import fid, kid


def test_fid_contre_formule_exacte():
    g = torch.Generator().manual_seed(0)
    a, b = (torch.randn(200_000, 3, generator=g, dtype=torch.float64) for _ in range(2))
    # Gaussiennes diagonales : |écart des moyennes|² + somme des (s1 - s2)².
    b = b * torch.tensor([2.0, 1.0, 0.5]) + torch.tensor([1.0, 0.0, 0.0])
    assert fid(a, b) == pytest.approx(1 + 1 + 0.25, abs=0.05)
    assert fid(a, a) == pytest.approx(0, abs=1e-6)


def test_kid_nul_pour_une_meme_distribution():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(3000, 16, generator=g), torch.randn(3000, 16, generator=g)
    assert abs(kid(a, b)) < 5e-3 < kid(a, b + 1)


def test_juge_et_augmentation():
    x = normaliser(torch.randint(0, 256, (4, 3, 64, 64), dtype=torch.uint8))
    y = secouer(x)
    assert y.shape == x.shape and y.min() >= -1 and y.max() <= 1
    assert reseau(3, 43, 8)(x).shape == (4, 43)
