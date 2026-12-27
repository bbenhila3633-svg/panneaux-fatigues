"""Entraîne le CGAN ou la diffusion. Relancer la même commande reprend l'entraînement.

Exemples :
    python scripts/entrainer.py cgan --iterations 40000
    python scripts/entrainer.py diffusion --iterations 40000 --minutes 150
"""
import argparse
import copy
import csv
import math
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from panneaux.diffusion import Diffusion
from panneaux.modeles import CANAUX_BRUIT, Discriminateur, Generateur, UNet
from panneaux.paires import Paires

# Écart moyen entre deux usures simulées de même niveau (1) mais de hasard différent,
# mesuré sur 150 photos : décoloration, rouille, saleté, rayures.
DIVERSITE = (0.0075, 0.060, 0.046, 0.029)


@torch.no_grad()
def moyenner(ema, modele, it, decroissance=0.999):
    d = min(decroissance, (1 + it) / (10 + it))
    for a, b in zip(ema.parameters(), modele.parameters()):
        a.lerp_(b, 1 - d)


class EntrainementCGAN:
    def __init__(self, a, appareil):
        self.a, self.cuda = a, appareil == "cuda"
        self.config = dict(base=a.base or 32, perte=a.perte)
        self.G = Generateur(self.config["base"]).to(appareil)
        self.D = Discriminateur().to(appareil)
        self.ema = copy.deepcopy(self.G).requires_grad_(False)
        self.oG = torch.optim.Adam(self.G.parameters(), 1e-4, betas=(0.0, 0.99))
        self.oD = torch.optim.Adam(self.D.parameters(), 2e-4, betas=(0.0, 0.99))
        self.echelle = torch.amp.GradScaler(enabled=self.cuda)
        self.diversite = torch.tensor(DIVERSITE, device=appareil)
        self.etats = dict(G=self.G, D=self.D, ema=self.ema, oG=self.oG, oD=self.oD, echelle=self.echelle)

    def pertes_adverses(self, vrai, faux):
        if self.a.perte == "charniere":
            return F.relu(1 - vrai).mean() + F.relu(1 + faux).mean()
        return F.softplus(-vrai).mean() + F.softplus(faux).mean()  # -log D(x) - log(1 - D(G(z)))

    def perte_generateur(self, faux):
        return -faux.mean() if self.a.perte == "charniere" else F.softplus(-faux).mean()

    def etape(self, paires, it):
        propre, use, c, n = paires.lot(self.a.lot or 64)
        b, _, h, l = propre.shape
        m = b // 2
        # f1 : une usure par photo ; f2 : une autre usure pour la moitié du lot.
        z = torch.randn(b + m, CANAUX_BRUIT, h, l, device=propre.device)
        with torch.autocast(propre.device.type, torch.float16, enabled=self.cuda):
            f = self.G(torch.cat([propre, propre[:m]]), torch.cat([c, c[:m]]), torch.cat([n, n[:m]]), z)
        f1, f2 = f.float().split([b, m])

        # Phase 1 : le discriminateur.
        sr, nr = self.D(use, propre, c, n)
        sf, _ = self.D(f1.detach(), propre, c, n)
        perte_d, aux_d = self.pertes_adverses(sr, sf), F.mse_loss(nr, n)
        self.oD.zero_grad(set_to_none=True)
        (perte_d + self.a.poids_niveaux * aux_d).backward()
        self.oD.step()

        # Phase 2 : le générateur, discriminateur gelé.
        self.D.requires_grad_(False)
        s, nf = self.D(f1, propre, c, n)
        adv, aux = self.perte_generateur(s), F.mse_loss(nf, n)
        # Le L1 stabilise ; trop fort, il ferait la moyenne de toutes les usures possibles.
        l1 = F.l1_loss(f1, use)
        # Contre le mode collapse : deux bruits doivent varier autant que dans les données.
        div = (f1[:m] - f2).abs().mean((1, 2, 3))
        attendue = (n[:m] * self.diversite).amax(1)
        perte_div = (F.relu(attendue - div) / self.diversite.max()).mean()
        perte_g = (adv + self.a.poids_niveaux * aux + self.a.poids_l1 * l1
                   + self.a.poids_diversite * perte_div)
        self.oG.zero_grad(set_to_none=True)
        self.echelle.scale(perte_g).backward()
        self.echelle.step(self.oG); self.echelle.update()
        self.D.requires_grad_(True)
        moyenner(self.ema, self.G, it)
        return dict(perte_d=perte_d, perte_g=adv, l1=l1, niveaux_vrais=aux_d, niveaux_faux=aux,
                    diversite=div.mean(), diversite_attendue=attendue.mean(),
                    score_vrai=sr.mean(), score_faux=sf.mean())

    def generer(self, propre, c, n):
        return self.ema(propre, c, n)

    @torch.no_grad()
    def valider(self, lots):
        """Le L1 de l'usure seule : un niveau 0 doit laisser le panneau intact."""
        e = [F.l1_loss(self.ema(p, c, torch.zeros_like(n)), p) for p, _, c, n in lots[:2]]
        return dict(l1_niveau_zero=torch.stack(e).mean())


class EntrainementDiffusion:
    def __init__(self, a, appareil):
        self.a, self.appareil = a, appareil
        self.diffusion = Diffusion(planning=a.planning, cible=a.cible)
        self.config = dict(base=a.base or 64) | self.diffusion.config()
        self.U = UNet(6, self.config["base"], temps=True, abandon=0.1).to(appareil)
        self.ema = copy.deepcopy(self.U).requires_grad_(False).eval()
        self.o = torch.optim.AdamW(self.U.parameters(), 2e-4, weight_decay=1e-4)
        self.echelle = torch.amp.GradScaler(enabled=appareil == "cuda")
        self.etats = dict(U=self.U, ema=self.ema, o=self.o, echelle=self.echelle)

    def _perte(self, unet, lot):
        with torch.autocast(self.appareil, torch.float16, enabled=self.appareil == "cuda"):
            return self.diffusion.perte(unet, *lot)

    def etape(self, paires, it):
        for g in self.o.param_groups:
            g["lr"] = 2e-4 * min(1, (it + 1) / 1000)
        perte = self._perte(self.U, paires.lot(self.a.lot or 64))
        self.o.zero_grad(set_to_none=True)
        self.echelle.scale(perte).backward()
        self.echelle.unscale_(self.o)
        torch.nn.utils.clip_grad_norm_(self.U.parameters(), 1.0)
        self.echelle.step(self.o); self.echelle.update()
        moyenner(self.ema, self.U, it)
        return dict(perte=perte)

    def generer(self, propre, c, n):
        return self.diffusion.echantillonner(self.ema, propre, c, n, pas=30)

    @torch.no_grad()
    def valider(self, lots):
        return dict(perte_val=torch.stack([self._perte(self.ema, l) for l in lots]).mean())


def copier(dossier, cible):
    """Copie le suivi vers un dossier durable (Google Drive), sans jamais y laisser un fichier coupé."""
    cible.mkdir(parents=True, exist_ok=True)
    for f in dossier.iterdir():
        c = cible / f.name
        if f.suffix == ".tmp" or (f.suffix == ".png" and c.exists()):
            continue
        provisoire = c.with_name(c.name + ".tmp")
        shutil.copyfile(f, provisoire)
        provisoire.replace(c)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("modele", choices=("cgan", "diffusion"))
    p.add_argument("--donnees", default="data/gtsrb64.npz")
    p.add_argument("--sortie", type=Path, default=Path("checkpoints"))
    p.add_argument("--copie", type=Path, help="dossier durable, par exemple sur Google Drive")
    p.add_argument("--copie-minutes", type=float, default=25)
    p.add_argument("--iterations", type=int, default=40_000)
    p.add_argument("--minutes", type=float, default=math.inf, help="arrêt propre après ce délai")
    p.add_argument("--lot", type=int, help="taille du lot (64 par défaut)")
    p.add_argument("--versions", type=int, default=3, help="usures simulées par photo")
    p.add_argument("--base", type=int, help="largeur du réseau (32 pour le CGAN, 64 pour la diffusion)")
    p.add_argument("--limite", type=int, help="nombre de photos, pour un essai rapide")
    p.add_argument("--suivi", type=int, default=1000, help="sauvegarde toutes les N itérations")
    p.add_argument("--perte", choices=("charniere", "non_saturante"), default="charniere")
    p.add_argument("--poids-l1", type=float, default=5.0)
    p.add_argument("--poids-niveaux", type=float, default=5.0)
    p.add_argument("--poids-diversite", type=float, default=5.0)
    p.add_argument("--planning", choices=("cosinus", "lineaire"), default="cosinus")
    p.add_argument("--cible", choices=("v", "eps"), default="v")
    a = p.parse_args()

    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    dossier = a.sortie / a.modele
    dossier.mkdir(parents=True, exist_ok=True)
    fichier = dossier / "dernier.pt"
    copie = a.copie / a.modele if a.copie else None
    if copie and (copie / "dernier.pt").exists() and not fichier.exists():
        print("Reprise depuis", copie, flush=True)
        for f in copie.iterdir():
            if f.suffix != ".tmp":
                shutil.copyfile(f, dossier / f.name)

    E = (EntrainementCGAN if a.modele == "cgan" else EntrainementDiffusion)(a, appareil)
    debut = 0
    if fichier.exists():
        etat = torch.load(fichier, map_location=appareil, weights_only=True)
        if etat["config"] != E.config:
            raise SystemExit(f"{fichier} a été entraîné avec {etat['config']} : changez --sortie.")
        for k, m in E.etats.items():
            m.load_state_dict(etat[k])
        debut = etat["iteration"]
        torch.manual_seed(debut)
        print("Reprise à l'itération", debut, flush=True)
    if debut >= a.iterations:
        print("Entraînement déjà terminé.")
        return

    cache = None if a.limite else Path(a.donnees).with_name(f"paires_x{a.versions}.npz")
    train = Paires(a.donnees, "train", appareil, a.versions, cache, a.limite)
    val = Paires(a.donnees, "val", appareil, limite=a.limite)
    print(f"{appareil} | {len(train)} paires d'entraînement, {len(val)} de validation", flush=True)
    g = torch.Generator().manual_seed(0)
    fixes = torch.randperm(len(val), generator=g)[:1024].to(appareil)
    lots_val = [val.prendre(j) for j in fixes.split(64)]
    grille = [t[:8] for t in lots_val[0]]

    depart, copie_le, sommes, vus = time.time(), time.time(), {}, 0
    for it in range(debut, a.iterations):
        for k, v in E.etape(train, it).items():
            sommes[k] = sommes.get(k, 0) + v.detach()
        vus += 1
        if it - debut == 99:
            print(f"Vitesse : {100 / (time.time() - depart):.1f} itérations/s", flush=True)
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
        if not all(math.isfinite(v) for v in ligne.values()):
            raise RuntimeError("Perte non finie : la dernière sauvegarde saine est conservée.")
        nouveau = not (dossier / "journal.csv").exists()
        with open(dossier / "journal.csv", "a", newline="") as f:
            w = csv.DictWriter(f, ligne)
            if nouveau:
                w.writeheader()
            w.writerow(ligne)
        provisoire = fichier.with_suffix(".tmp")
        torch.save({k: m.state_dict() for k, m in E.etats.items()}
                   | dict(iteration=it + 1, config=E.config), provisoire)
        provisoire.replace(fichier)
        if copie and (fini or time.time() - copie_le > a.copie_minutes * 60):
            copier(dossier, copie)
            copie_le = time.time()
        sommes, vus = {}, 0
        if fini:
            break


if __name__ == "__main__":
    main()
