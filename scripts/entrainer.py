"""Entraîne le CGAN ou la diffusion. Relancer la même commande reprend l'entraînement.

Exemples :
    python scripts/entrainer.py cgan --iterations 40000
    python scripts/entrainer.py diffusion --iterations 60000 --minutes 170
"""
import argparse
import copy
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from panneaux.diffusion import echantillonner, perte_diffusion
from panneaux.modeles import CANAUX_BRUIT, Discriminateur, Generateur, UNet
from panneaux.paires import Paires


@torch.no_grad()
def moyenner(ema, modele, it, decroissance=0.999):
    d = min(decroissance, (1 + it) / (10 + it))
    for a, b in zip(ema.parameters(), modele.parameters()):
        a.lerp_(b, 1 - d)


class EntrainementCGAN:
    def __init__(self, a, appareil):
        self.a, self.G, self.D = a, Generateur(a.base or 48).to(appareil), Discriminateur().to(appareil)
        self.ema = copy.deepcopy(self.G).requires_grad_(False)
        self.oG = torch.optim.Adam(self.G.parameters(), 1e-4, betas=(0.0, 0.99))
        self.oD = torch.optim.Adam(self.D.parameters(), 2e-4, betas=(0.0, 0.99))
        self.etats = dict(G=self.G, D=self.D, ema=self.ema, oG=self.oG, oD=self.oD)

    def etape(self, paires, it):
        propre, use, c, n = paires.lot(self.a.lot)
        with torch.no_grad():
            faux = self.G(propre, c, n)
        sr, nr = self.D(use, propre, c, n)
        sf, _ = self.D(faux, propre, c, n)
        perte_d = F.relu(1 - sr).mean() + F.relu(1 + sf).mean()
        aux_d = F.mse_loss(nr, n)
        self.oD.zero_grad(set_to_none=True)
        (perte_d + self.a.poids_niveaux * aux_d).backward()
        self.oD.step()

        self.D.requires_grad_(False)
        b, _, h, l = propre.shape
        z1, z2 = torch.randn(2, b, CANAUX_BRUIT, h, l, device=propre.device)
        f1, f2 = self.G(propre, c, n, z1), self.G(propre, c, n, z2)
        s, nf = self.D(f1, propre, c, n)
        adv, aux = -s.mean(), F.mse_loss(nf, n)
        # Le L1 stabilise ; trop fort, il ferait la moyenne de toutes les usures possibles.
        l1 = F.l1_loss(f1, use)
        # Deux bruits doivent donner deux usures : sinon, mode collapse.
        div = (f1 - f2).abs().mean((1, 2, 3))
        perte_div = F.relu(0.1 * n.sum(1).clamp(max=1) - div).mean()
        perte_g = (adv + self.a.poids_niveaux * aux + self.a.poids_l1 * l1
                   + self.a.poids_diversite * perte_div)
        self.oG.zero_grad(set_to_none=True)
        perte_g.backward()
        self.oG.step()
        self.D.requires_grad_(True)
        moyenner(self.ema, self.G, it)
        return dict(perte_d=perte_d, perte_g_adv=adv, l1=l1, niveaux=aux, diversite=div.mean())

    def generer(self, propre, c, n):
        return self.ema(propre, c, n)

    def valider(self, lots):
        return {}


class EntrainementDiffusion:
    def __init__(self, a, appareil):
        self.a, self.appareil = a, appareil
        self.U = UNet(6, a.base or 64, temps=True, abandon=0.1).to(appareil)
        self.ema = copy.deepcopy(self.U).requires_grad_(False).eval()
        self.o = torch.optim.AdamW(self.U.parameters(), 2e-4, weight_decay=1e-4)
        self.echelle = torch.amp.GradScaler(enabled=appareil == "cuda")
        self.etats = dict(U=self.U, ema=self.ema, o=self.o, echelle=self.echelle)

    def etape(self, paires, it):
        for g in self.o.param_groups:
            g["lr"] = 2e-4 * min(1, (it + 1) / 1000)
        with torch.autocast(self.appareil, torch.float16, enabled=self.appareil == "cuda"):
            perte = perte_diffusion(self.U, *(paires.lot(self.a.lot)))
        self.o.zero_grad(set_to_none=True)
        self.echelle.scale(perte).backward()
        self.echelle.unscale_(self.o)
        torch.nn.utils.clip_grad_norm_(self.U.parameters(), 1.0)
        self.echelle.step(self.o); self.echelle.update()
        moyenner(self.ema, self.U, it)
        return dict(perte=perte)

    def generer(self, propre, c, n):
        return echantillonner(self.ema, propre, c, n, pas=30)

    @torch.no_grad()
    def valider(self, lots):
        return dict(perte_val=torch.stack([perte_diffusion(self.ema, *l) for l in lots]).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("modele", choices=("cgan", "diffusion"))
    p.add_argument("--donnees", default="data/gtsrb64.npz")
    p.add_argument("--sortie", type=Path, default=Path("checkpoints"))
    p.add_argument("--iterations", type=int, default=40_000)
    p.add_argument("--minutes", type=float, default=float("inf"), help="arrêt propre après ce délai")
    p.add_argument("--lot", type=int, default=128)
    p.add_argument("--versions", type=int, default=3, help="usures simulées par photo")
    p.add_argument("--base", type=int, help="largeur du réseau")
    p.add_argument("--limite", type=int, help="nombre de photos, pour un essai rapide")
    p.add_argument("--suivi", type=int, default=1000, help="sauvegarde toutes les N itérations")
    p.add_argument("--poids-l1", type=float, default=5.0)
    p.add_argument("--poids-niveaux", type=float, default=5.0)
    p.add_argument("--poids-diversite", type=float, default=5.0)
    a = p.parse_args()

    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    dossier = a.sortie / a.modele
    dossier.mkdir(parents=True, exist_ok=True)
    cache = None if a.limite else Path(a.donnees).with_name(f"paires_x{a.versions}.npz")
    train = Paires(a.donnees, "train", appareil, a.versions, cache, a.limite)
    val = Paires(a.donnees, "val", appareil, limite=a.limite)
    print(f"{appareil} | {len(train)} paires d'entraînement, {len(val)} de validation", flush=True)

    E = (EntrainementCGAN if a.modele == "cgan" else EntrainementDiffusion)(a, appareil)
    fichier, debut = dossier / "dernier.pt", 0
    if fichier.exists():
        etat = torch.load(fichier, map_location=appareil, weights_only=True)
        for k, m in E.etats.items():
            m.load_state_dict(etat[k])
        debut = etat["iteration"]
        torch.manual_seed(debut)
        print("Reprise à l'itération", debut, flush=True)

    g = torch.Generator().manual_seed(0)
    fixes = torch.randperm(len(val), generator=g)[:min(1024, len(val))].to(appareil)
    lots_val = [val.prendre(j) for j in fixes.split(a.lot)]
    grille = [t[:8] for t in lots_val[0]]
    depart, sommes, vus = time.time(), {}, 0
    for it in range(debut, a.iterations):
        for k, v in E.etape(train, it).items():
            sommes[k] = sommes.get(k, 0) + v.detach()
        vus += 1
        fini = it + 1 == a.iterations or time.time() - depart > a.minutes * 60
        if (it + 1) % a.suivi and not fini:
            continue
        with torch.random.fork_rng(devices=[0] if appareil == "cuda" else []):
            torch.manual_seed(0)  # même bruit à chaque suivi : courbes et grilles comparables
            ligne = dict(iteration=it + 1, minutes=round((time.time() - depart) / 60, 2))
            ligne |= {k: round(float(v), 5) for k, v in
                      ({k: s / vus for k, s in sommes.items()} | E.valider(lots_val)).items()}
            propre, use, c, n = grille
            save_image(torch.cat([propre, use, E.generer(propre, c, n)]) / 2 + .5,
                       dossier / f"grille_{it + 1:06d}.png")
        print(ligne, flush=True)
        if not all(torch.isfinite(torch.tensor(float(v))) for v in ligne.values()):
            raise RuntimeError("Perte non finie : la dernière sauvegarde saine est conservée.")
        nouveau = not (dossier / "journal.csv").exists()
        with open(dossier / "journal.csv", "a", newline="") as f:
            w = csv.DictWriter(f, ligne)
            if nouveau:
                w.writeheader()
            w.writerow(ligne)
        temporaire = fichier.with_suffix(".tmp")
        torch.save({k: m.state_dict() for k, m in E.etats.items()}
                   | dict(iteration=it + 1, base=a.base), temporaire)
        temporaire.replace(fichier)
        sommes, vus = {}, 0
        if fini:
            break


if __name__ == "__main__":
    main()
