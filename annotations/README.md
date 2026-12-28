# Panneaux réellement usés de GTSRB

GTSRB n'indique pas l'état des panneaux. Un tri automatique (`scripts/reperer_uses.py`) a choisi
400 photos candidates, que deux personnes ont annotées séparément : usé, pas usé ou impossible à dire.

| Mesure | Résultat |
|---|---:|
| Accord sur les 400 photos (3 réponses) | 69,8 % |
| Kappa de Cohen (3 réponses) | 0,42 |
| Kappa de Cohen sans « impossible à dire » (341 photos) | 0,50 |

L'accord est modéré : l'usure légère est difficile à juger sur de petites photos. On ne garde donc
que les panneaux jugés usés par les **deux** annotateurs.

| Partie de GTSRB | Panneaux | Photos |
|---|---:|---:|
| Test | 11 | 41 |
| Entraînement | 32 | 546 |
| **Total** | **43** | **587** |

- `annotateur_1.csv`, `annotateur_2.csv` : réponses brutes (1 = usé, 0 = pas usé, x = impossible à dire).
- `panneaux_uses.csv` : panneaux retenus. La colonne `panneau` relie les photos d'un même panneau.
  Dans le test, où GTSRB ne donne pas cette information, le regroupement a été fait à l'œil.

**Limites**

- Les candidats viennent d'un tri automatique : ils ne représentent pas tous les panneaux usés de GTSRB.
- Autocollants et graffitis sont comptés comme de l'usure, mais notre simulation ne les reproduit pas.
- Les 32 panneaux de la partie entraînement sont retirés de l'entraînement du classifieur. Les
  modèles génératifs, eux, les ont déjà vus comme des panneaux « propres ».
