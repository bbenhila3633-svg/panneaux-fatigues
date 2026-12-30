# Résultats

Réglages choisis sur la validation (règle dans `scripts/choisir_reglages.py`), puis mesures sur le
test de GTSRB (12 630 images), avec trois tirages par modèle. GPU : NVIDIA L4.

## Qualité des images

| Modèle | FID | KID x 1000 | Classe reconnue | Erreur niveaux | Diversité | Fond modifié | Temps par image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Panneau laissé propre | 40,21 | 22,30 | 99,3 % | 0,247 | 0 | 0 | |
| CGAN | 12,00 ± 0,03 | 4,67 ± 0,03 | 97,8 % | 0,040 | 3,50 | 0,30 | **1 ms** |
| Diffusion, 50 étapes | 3,83 ± 0,03 | 0,92 ± 0,01 | 98,3 % | 0,037 | 3,66 | 0,10 | 104 ms |
| Hybride, 15 étapes, force 0,3 | 3,84 ± 0,03 | 0,86 ± 0,01 | 98,3 % | 0,034 | 3,29 | 0,08 | 32 ms |
| Simulateur (référence) | 1,91 | -0,04 | 98,0 % | 0,035 | 3,86 | 0 | |

FID, KID, erreur et fond modifié : plus bas = mieux. Diversité et fond modifié sont des écarts moyens
de pixels, en pourcentage. ± : écart-type sur trois tirages. Le temps est une moyenne par image, avec des
lots de 128 images : une image générée seule prend plus de temps.

![Comparaison des modèles](../figures/comparaison.png)
![Qualité et temps de calcul](../figures/compromis.png)

**Lecture**

- L'hybride a le même FID que la diffusion (3,84 contre 3,83), avec 3,2 fois moins de temps.
- Il est nettement plus réaliste que le CGAN (12,00), mais environ 32 fois plus lent.
- Sa diversité est un peu plus faible que celle de la diffusion : il garde une partie du brouillon du CGAN.
- Sur la validation, une diffusion à 100 étapes descend un peu plus bas que l'hybride (5,73 contre
  6,01), pour un temps 6,5 fois plus long.

## Utilité pour reconnaître les panneaux usés

Même classifieur, même nombre d'images et d'itérations ; seule change la source des panneaux usés
ajoutés à l'entraînement. Trois entraînements par ligne.

| Panneaux usés ajoutés | Usure simulée | Usure réelle (43 panneaux) | Confiance, usure réelle |
|---|---:|---:|---:|
| Aucun | 89,4 ± 0,4 % | **95,2 ± 1,0 %** | 85,9 ± 1,3 % |
| Simulateur | 97,2 ± 0,3 % | 93,7 ± 1,3 % | 87,3 ± 1,3 % |
| CGAN | 97,3 ± 0,2 % | 93,9 ± 3,2 % | 87,2 ± 1,9 % |
| Diffusion | 97,2 ± 0,1 % | 94,9 ± 2,2 % | 87,9 ± 2,5 % |
| Hybride | 97,2 ± 0,1 % | 94,3 ± 0,7 % | 88,1 ± 1,0 % |

![Utilité des images générées](../figures/utilite.png)

**Lecture**

- **Usure simulée :** gain net d'environ 8 points, le même avec le simulateur qu'avec les modèles.
- **Usure réelle : aucun gain démontré.** Les taux sont même un peu plus bas qu'avec des panneaux
  propres. Avec 43 panneaux, un seul panneau pèse 2,3 points, et les entraînements varient d'autant.
- La confiance dans la bonne classe monte d'un à deux points, mais trois entraînements ne suffisent
  pas pour l'affirmer. Cette mesure ne remplace pas le critère fixé, qui est le taux de reconnaissance.

**Explications possibles, non vérifiées :** le classifieur sans panneaux usés est déjà à 95 % ; et beaucoup
de ces panneaux portent des autocollants ou des graffitis, que le simulateur ne reproduit pas.

## Second test réel : 43 panneaux trouvés sur le web

Panneaux de Wikimedia Commons jugés usés par les deux annotateurs (règles fixées à l'avance, liste et sources dans
[annotations/README.md](../annotations/README.md)). Mêmes classifieurs que ci-dessus. L'intervalle vient
d'un bootstrap sur les panneaux et les entraînements (`scripts/bilan_web.py`).

| Panneaux usés ajoutés | Panneaux reconnus | Écart avec « aucun » | Intervalle à 95 % |
|---|---:|---:|---:|
| Aucun | 41,1 ± 6,7 % | | |
| Simulateur | 46,5 ± 2,3 % | + 5,4 points | de - 5,4 à + 16,3 |
| CGAN | 48,8 ± 4,0 % | + 7,8 points | de - 4,7 à + 19,4 |
| Diffusion | 48,1 ± 5,4 % | + 7,0 points | de - 5,4 à + 19,4 |
| Hybride | 45,0 ± 5,9 % | + 3,9 points | de - 8,5 à + 15,5 |

![Exemples de panneaux du web](../figures/web_exemples.png)

*Nombre de classifieurs, sur 15, qui reconnaissent le panneau. Auteurs et licences : `annotations/photos_web.csv`.*

**Lecture**

- **Aucun gain démontré non plus.** Les écarts vont dans le bon sens, mais tous les intervalles contiennent zéro.
- **Ces panneaux sont bien plus difficiles que ceux de GTSRB** (41 % contre 95 %). Les 10 panneaux du web jugés
  *pas usés* sont, eux, reconnus à 90 % : le type de photo n'explique donc pas tout.
- **La forme aide beaucoup** (observation faite après coup) : les stops et les cédez-le-passage, seuls à avoir leur forme,
  restent reconnus dans 85 % des cas, contre 27 % pour les autres panneaux usés.
- Une partie des erreurs vient sans doute du dessin (fond jaune, chiffres bleus, « km »), différent de GTSRB. Ces
  données ne permettent pas de séparer cet effet de celui de l'usure.

## Ablation

On change un choix d'entraînement, on réentraîne avec le même nombre d'itérations, puis on mesure sur la
**validation** (un entraînement et un tirage par ligne). Hybride : 15 étapes, force 0,3.

| Modèle | Variante | FID | Diversité | Erreur niveaux | Fond modifié |
|---|---|---:|---:|---:|---:|
| CGAN | **complet** | 15,64 | **3,40** | 0,042 | 0,33 |
| CGAN | sans perte de diversité | **9,80** | 0,46 | 0,037 | 0,04 |
| Hybride | **complet** | **6,01** | **3,17** | 0,035 | 0,07 |
| Hybride | CGAN sans perte de diversité | 6,49 | 1,54 | 0,036 | 0,06 |
| Diffusion, 50 étapes | **cible `v`, planning cosinus** | **6,15** | 3,55 | 0,038 | 0,08 |
| Diffusion, 50 étapes | cible `eps`, planning linéaire (DDPM) | 36,85 | 4,85 | 0,105 | 1,10 |
| Hybride | diffusion `eps`, planning linéaire | 7,77 | 3,28 | 0,041 | 0,19 |

Diversité du simulateur : 3,72. Images : `resultats/ablation_*.png` (de haut en bas : propre, simulateur,
modèle seul, hybride).

**Lecture**

- **La perte de diversité évite le *mode collapse*.** Sans elle, deux tirages du CGAN donnent presque la
  même usure (0,46 contre 3,40).
- **Elle a un prix :** le CGAN seul a un moins bon FID avec elle (15,64 contre 9,80). Le FID compare des ensembles
  d'images ; il ne voit pas que deux tirages du même panneau se ressemblent.
- **L'hybride corrige ce défaut :** avec la perte de diversité, il est meilleur sur le FID et sur la diversité.
- **Les choix d'origine de DDPM marchent beaucoup moins bien ici** (36,85 contre 6,15) : il reste du bruit
  sur certaines images. La diversité de 4,85 vient sans doute de ce bruit, pas d'usures plus variées.

**Limites :** la cible et le planning changent ensemble, on ne sait donc pas lequel compte le plus. La force
0,3 a été choisie pour le modèle principal. Un seul entraînement par variante.

## Critères fixés le 28 décembre, avant tout résultat

| Critère | Cible | Résultat | Atteint |
|---|---|---|:---:|
| Réalisme | FID et KID meilleurs que le panneau propre | 3,84 contre 40,21 ; 0,86 contre 22,30 | Oui |
| Réalisme de l'hybride | FID au plus 10 % au-dessus de la diffusion | + 0,4 % | Oui |
| Sens conservé | Au plus 5 points sous l'usure simulée | 98,3 % contre 98,0 % | Oui |
| Contrôle | Au plus 1,5 fois l'erreur de l'usure simulée | 0,99 fois | Oui |
| Diversité | Au moins la moitié de l'usure simulée | 85 % | Oui |
| Vitesse | Au moins 2 fois plus rapide que la diffusion | 3,2 fois | Oui |
| Utilité | Gain sur les vrais panneaux usés | 94,3 % contre 95,2 % | **Non** |

**Réponse à la question de recherche :** oui, l'hybride est aussi réaliste que la diffusion seule à 50
étapes, pour un temps environ trois fois plus court. Le réalisme est mesuré par rapport à l'usure
*simulée* ; ces résultats ne prouvent pas que les images ressemblent à de l'usure réelle.
