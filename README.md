# Amélioration de la visibilité des panneaux routiers

**Projet « Panneaux fatigués », groupe 1.** Simulation de panneaux usés par fusion d'un
Conditional GAN et d'un modèle de diffusion.

Un panneau décoloré, rouillé ou sale se reconnaît moins bien. Ce projet génère des panneaux
usés à partir de vraies photos, pour aider les conducteurs à s'entraîner à les reconnaître.

![Niveaux d'usure](figures/usure_niveaux.png)

Les objectifs, les exigences et le calendrier sont dans le
[cahier des charges](docs/cahier_des_charges.md).

## Avancement

- [x] Préparation des données GTSRB
- [x] Simulation paramétrée de l'usure
- [x] Code du CGAN, de la diffusion et du modèle hybride
- [x] Entraînement sur GPU (CGAN : 36 019 itérations, diffusion : 40 000)
- [x] Évaluation et comparaison
- [x] Ablation
- [x] Quiz de démonstration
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

Le notebook [entrainement.ipynb](notebooks/entrainement.ipynb) entraîne les modèles sur GPU
(Tesla T4, puis NVIDIA L4 à partir de 14 173 itérations pour le CGAN et de 32 795 pour la
diffusion ; [version Colab](https://colab.research.google.com/github/bbenhila3633-svg/panneaux-fatigues/blob/main/notebooks/entrainement.ipynb)).
Les choix techniques sont expliqués dans [docs/methode.md](docs/methode.md).

Courbes d'apprentissage (journaux dans `resultats/entrainement/`, tracés par
`scripts/figures_entrainement.py`) :

![Courbes du CGAN](figures/courbes_cgan.png)
![Courbe de la diffusion](figures/courbes_diffusion.png)

## Évaluation

Le notebook [evaluation.ipynb](notebooks/evaluation.ipynb) compare les trois modèles
([version Colab](https://colab.research.google.com/github/bbenhila3633-svg/panneaux-fatigues/blob/main/notebooks/evaluation.ipynb)).
Les réglages sont choisis sur la validation ; le test ne sert qu'aux résultats finaux.

| Mesure | Question |
|---|---|
| FID, KID | Les images ressemblent-elles à l'usure de référence ? |
| Classe reconnue | Le panneau garde-t-il son sens ? |
| Erreur sur les niveaux | L'usure demandée est-elle respectée ? |
| Diversité | Deux tirages donnent-ils deux usures différentes ? |
| Fond modifié | Le modèle touche-t-il à ce qui n'est pas le panneau ? |
| Temps par image (lots de 128) | Quel est le coût de chaque modèle ? |
| Utilité | Un classifieur entraîné avec ces images reconnaît-il mieux les panneaux usés ? |

## Résultats sur le test

| Modèle | FID | Classe reconnue | Temps par image |
|---|---:|---:|---:|
| Panneau laissé propre | 40,2 | 99,3 % | |
| CGAN | 12,0 | 97,8 % | 1 ms |
| Diffusion, 50 étapes | 3,83 | 98,3 % | 104 ms |
| **Hybride, 15 étapes** | **3,84** | 98,3 % | **32 ms** |
| Simulateur (référence) | 1,9 | 98,0 % | |

![Comparaison des modèles](figures/comparaison.png)

- **L'hybride est aussi réaliste que la diffusion, en environ trois fois moins de temps.**
- Entraîner un classifieur avec ces images améliore la reconnaissance de l'usure simulée (de 89 à 97 %),
  mais **aucun gain n'est démontré sur de vrais panneaux usés**, ni sur 43 panneaux de GTSRB, ni sur 43 panneaux trouvés sur le web.

Tableaux complets, limites et critères : [docs/resultats.md](docs/resultats.md).

Le notebook [ablation.ipynb](notebooks/ablation.ipynb) mesure l'effet de nos choix techniques
([version Colab](https://colab.research.google.com/github/bbenhila3633-svg/panneaux-fatigues/blob/main/notebooks/ablation.ipynb)) :

- sans la perte de diversité, le CGAN produit presque toujours la même usure (diversité de 0,46 au lieu de 3,40) ;
- avec les choix d'origine de DDPM, le FID de la diffusion passe de 6,2 à 36,9 sur la validation.

## Quiz

Télécharger [quiz/quiz.html](quiz/quiz.html) et l'ouvrir dans un navigateur, sans connexion : 10 panneaux
de plus en plus usés, générés par le modèle hybride. Le notebook [quiz.ipynb](notebooks/quiz.ipynb) crée cette page
([version Colab](https://colab.research.google.com/github/bbenhila3633-svg/panneaux-fatigues/blob/main/notebooks/quiz.ipynb)).
Les réponses s'exportent en CSV, sans nom ni donnée personnelle.

![Usure croissante générée par le modèle hybride](figures/progression.png)

## Auteurs

Ouassim Derja et Badreddine Benhila
