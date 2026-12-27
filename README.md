# Amélioration de la visibilité des panneaux routiers

**Projet « Panneaux fatigués », groupe 1.** Simulation de panneaux usés par fusion d'un
Conditional GAN et d'un modèle de diffusion.

Un panneau décoloré, rouillé ou sale se reconnaît moins bien. Ce projet génère des panneaux
usés à partir de vraies photos, pour aider les conducteurs à s'entraîner à les reconnaître.

![Niveaux d'usure](figures/usure_niveaux.png)

## Avancement

- [x] Préparation des données GTSRB
- [x] Simulation paramétrée de l'usure
- [x] Code du CGAN, de la diffusion et du modèle hybride
- [ ] Entraînement sur GPU
- [ ] Évaluation et comparaison
- [ ] Quiz de démonstration
- [ ] Rapport

## Données

[GTSRB](https://benchmark.ini.rub.de/gtsrb_news.html) contient 43 classes de panneaux allemands.
Les photos sont recadrées autour du panneau et ramenées à 64x64 pixels.

| Entraînement | Validation | Test |
|---:|---:|---:|
| 33 360 | 5 849 | 12 630 |

GTSRB contient une trentaine de photos de chaque panneau physique. La validation est donc
séparée par panneau, et non par image, pour ne pas évaluer sur des quasi-doublons.

## Usure simulée

GTSRB n'indique pas quels panneaux sont usés. On simule quatre défauts, réglés chacun de 0 à 1 :
décoloration, rouille, saleté et rayures. L'usure reste sur le panneau et suit l'éclairage de la photo.

**Limites :** c'est une approximation de l'usure réelle, dont les paramètres sont réglés à l'œil.
La forme du panneau est supposée vue de face, donc le contour déborde un peu s'il est incliné.

## Utilisation

```bash
pip install -r requirements.txt
python scripts/preparer_donnees.py   # télécharge environ 350 Mo
python scripts/figures_donnees.py
python -m pytest -q
```

## Entraînement

[Ouvrir le notebook dans Colab](https://colab.research.google.com/github/bbenhila3633-svg/panneaux-fatigues/blob/main/notebooks/entrainement.ipynb),
choisir un GPU T4, puis « Tout exécuter ». Les choix techniques sont expliqués dans
[docs/methode.md](docs/methode.md).

## Auteurs

Ouassim Derja et Badreddine Benhila
