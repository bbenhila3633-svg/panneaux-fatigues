import pytest
import torch

from panneaux.diffusion import coefficients, echantillonner, hybride, perte_diffusion
from panneaux.modeles import Discriminateur, Generateur, UNet


@pytest.fixture
def lot():
    torch.manual_seed(0)
    return torch.rand(2, 3, 64, 64) * 2 - 1, torch.tensor([1, 14]), torch.rand(2, 4)


def test_generateur_part_de_l_identite(lot):
    x, c, n = lot
    assert torch.allclose(Generateur(16)(x, c, n), x)


def test_discriminateur(lot):
    x, c, n = lot
    s, niveaux = Discriminateur(16)(x, x, c, n)
    assert s.shape == (2, 1, 4, 4) and niveaux.shape == (2, 4)


def test_gradients_de_la_diffusion(lot):
    x, c, n = lot
    u = UNet(6, 16, temps=True)
    perte_diffusion(u, x, x, c, n).backward()
    assert all(p.grad is not None for p in u.parameters())


class Oracle(torch.nn.Module):
    """Prédit v exactement pour une image cible connue."""

    def __init__(self, cible):
        super().__init__()
        self.cible = cible

    def forward(self, x, classe, niveaux, t):
        a, s = coefficients(t)
        e = (x[:, :3] - a * self.cible) / s
        return a * e - s * self.cible


@pytest.mark.parametrize("force", [0.3, 1.0])
def test_echantillonneur_retrouve_la_cible(lot, force):
    x, c, n = lot
    cible = x.flip(0) * 0.9
    y = echantillonner(Oracle(cible), x, c, n, pas=5, depart=x, force=force)
    assert torch.allclose(y, cible, atol=1e-3)


def test_hybride(lot):
    x, c, n = lot
    g, u = Generateur(16).eval(), UNet(6, 16, temps=True).eval()
    assert torch.equal(hybride(g, u, x, c, n, force=0), g(x, c, n, torch.zeros(2, 4, 64, 64)))
    y = hybride(g, u, x, c, n, pas=2)
    assert y.shape == x.shape and y.isfinite().all()


def test_tailles_par_defaut(lot):
    x, c, n = lot
    with torch.no_grad():
        assert Generateur()(x, c, n).shape == x.shape
        u = UNet(6, 64, temps=True)
        assert u(torch.cat([x, x], 1), c, n, torch.rand(2)).shape == x.shape
        assert Discriminateur()(x, x, c, n)[0].shape == (2, 1, 4, 4)
