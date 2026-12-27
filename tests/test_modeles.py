import pytest
import torch

from panneaux.diffusion import Diffusion
from panneaux.modeles import Discriminateur, Generateur, UNet


@pytest.fixture
def lot():
    torch.manual_seed(0)
    return torch.rand(2, 3, 64, 64) * 2 - 1, torch.tensor([1, 14]), torch.rand(2, 4)


def test_generateur_part_de_l_identite(lot):
    x, c, n = lot
    assert torch.allclose(Generateur(16)(x, c, n), x)


def test_tailles_par_defaut(lot):
    x, c, n = lot
    with torch.no_grad():
        assert Generateur()(x, c, n).shape == x.shape
        u = UNet(6, 64, temps=True)
        assert u(torch.cat([x, x], 1), c, n, torch.rand(2)).shape == x.shape
        scores, niveaux = Discriminateur()(x, x, c, n)
    assert scores.shape == (2, 1, 4, 4) and niveaux.shape == (2, 4)


@pytest.mark.parametrize("planning", ["cosinus", "lineaire"])
def test_bruitage(planning):
    ab = Diffusion(planning=planning).alpha_bar
    assert len(ab) == 1001 and ab[0] == 1 and ab[-1] < 1e-4
    assert (ab[1:] < ab[:-1]).all()


@pytest.mark.parametrize("cible", ["v", "eps"])
def test_gradients_de_la_diffusion(lot, cible):
    x, c, n = lot
    u = UNet(6, 16, temps=True)
    Diffusion(cible=cible).perte(u, x, x, c, n).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in u.parameters())


class Oracle(torch.nn.Module):
    """Donne la prédiction exacte pour une image cible connue."""

    def __init__(self, d, x0):
        super().__init__()
        self.d, self.x0 = d, x0

    def forward(self, x, classe, niveaux, t):
        a, s = self.d.coefficients((t * self.d.T).round().long())
        eps = (x[:, :3] - a * self.x0) / s
        return eps if self.d.cible == "eps" else a * eps - s * self.x0


@pytest.mark.parametrize("cible", ["v", "eps"])
@pytest.mark.parametrize("force,eta", [(0.3, 0), (1.0, 0), (1.0, 1)])
def test_echantillonneur_retrouve_la_cible(lot, cible, force, eta):
    x, c, n = lot
    d, x0 = Diffusion(cible=cible), x.flip(0) * 0.9
    y = d.echantillonner(Oracle(d, x0), x, c, n, pas=8, depart=x, force=force, eta=eta)
    assert torch.allclose(y, x0, atol=1e-3)


def test_hybride(lot):
    x, c, n = lot
    d, g, u = Diffusion(), Generateur(16).eval(), UNet(6, 16, temps=True).eval()
    assert torch.allclose(d.hybride(g, u, x, c, n, force=0), x)  # générateur neuf = identité
    y = d.hybride(g, u, x, c, n, pas=2)
    assert y.shape == x.shape and y.isfinite().all()
