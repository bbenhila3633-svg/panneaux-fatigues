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

# Second test : photos de Wikimedia Commons

43 panneaux, c'est peu. `photos_web.csv` ajoute 62 panneaux candidats (60 photos), trouvés dans les catégories
« rusty », « weathered » et « damaged road signs » et parmi les panneaux du Maroc. Chaque ligne donne la
classe, le cadre, l'auteur, la licence et la page source. `scripts/photos_web.py` télécharge les photos, les
recadre en 64x64 et crée la page d'annotation. Les photos ne sont pas dans ce dépôt.

**Règles fixées le 29 décembre 2026, avant toute annotation et tout résultat**

- Ces photos ne servent jamais à l'entraînement ni au choix des réglages.
- On garde les panneaux jugés usés par les **deux** annotateurs (`panneaux_web.csv`).
- Avec 30 panneaux ou plus, on donne le taux de reconnaissance. Avec moins, on montre seulement des exemples.
- Le résultat est donné à part de celui des 43 panneaux de GTSRB, quel qu'il soit. Les critères du projet ne changent pas.

**Résultat de l'annotation (30 décembre 2026)**

| Mesure | Résultat |
|---|---:|
| Accord sur les 62 panneaux | 85,5 % |
| Kappa de Cohen | 0,60 |
| Usés selon les deux annotateurs | **43** |
| Pas usés selon les deux | 10 |
| Désaccords, écartés | 9 |

Le minimum de 30 panneaux est atteint : on donnera donc un taux de reconnaissance. Ces 43 panneaux, un par photo, n'ont
rien à voir avec les 43 panneaux de GTSRB : l'égalité est un hasard. Fichiers : `annotateur_web_1.csv`,
`annotateur_web_2.csv` (réponses brutes) et `panneaux_web.csv` (accords seulement).

**Limites connues d'avance**

- La plupart des panneaux viennent de Tchéquie et de Pologne. Leur dessin diffère parfois de celui des panneaux allemands,
  par exemple un fond jaune ou « km » sous le chiffre : une erreur ne vient pas toujours de l'usure.
- Les classes ont été attribuées à l'œil. Sur les panneaux très rouillés, seule la forme permet de les reconnaître.
- Ces photos montrent souvent des cas extrêmes : elles ne représentent pas l'usure moyenne.
