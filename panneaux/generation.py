"""Chargement des modèles entraînés et génération par lots."""
import time
from pathlib import Path

import torch

from .diffusion import Diffusion
from .juges import normaliser
from .modeles import Generateur, UNet

METHODES = ("cgan", "diffusion", "hybride")


class Modeles:
    def __init__(self, dossier, appareil, cgan=None, diffusion=None):
        """cgan, diffusion : dossiers d'un modèle à utiliser à la place du modèle principal (ablation)."""
        self.appareil, self.iterations = appareil, {}
        c = self._lire(Path(cgan or Path(dossier) / "cgan") / "dernier.pt", "cgan")
        self.G = Generateur(c["config"]["base"]).to(appareil)
        self.G.load_state_dict(c["ema"])
        d = self._lire(Path(diffusion or Path(dossier) / "diffusion") / "dernier.pt", "diffusion")
        cfg = dict(d["config"])
        self.U = UNet(6, cfg.pop("base"), temps=True).to(appareil)
        self.U.load_state_dict(d["ema"])
        self.D = Diffusion(**cfg)
        self.G.eval(), self.U.eval()

    def _lire(self, fichier, nom):
        etat = torch.load(fichier, map_location=self.appareil, weights_only=True)
        self.iterations[nom] = etat["iteration"]
        return etat

    @torch.no_grad()
    def generer(self, methode, x, y, niveaux, graine=0, pas=50, force=0.5, taille=128):
        """Images uint8 et temps moyen par image, en millisecondes."""
        if methode not in METHODES:
            raise ValueError(methode)
        cuda = self.appareil == "cuda"
        torch.manual_seed(graine)
        sorties, temps, vus = [], 0.0, 0
        for i in range(0, len(x), taille):
            p = normaliser(x[i:i + taille].to(self.appareil))
            c, n = y[i:i + taille].to(self.appareil), niveaux[i:i + taille].to(self.appareil)
            if cuda:
                torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.autocast(self.appareil, torch.float16, enabled=cuda):
                if methode == "cgan":
                    s = self.G(p, c, n)
                elif methode == "diffusion":
                    s = self.D.echantillonner(self.U, p, c, n, pas=pas)
                else:
                    s = self.D.hybride(self.G, self.U, p, c, n, pas=pas, force=force)
            if cuda:
                torch.cuda.synchronize()
            # Le premier lot chauffe le GPU : on ne le compte pas, sauf s'il est seul.
            if i or len(x) <= taille:
                temps += time.perf_counter() - t
                vus += len(p)
            sorties.append(((s.float() + 1) * 127.5).round().clamp(0, 255).byte().cpu())
        return torch.cat(sorties), 1000 * temps / vus
