# Cahier des charges : Panneaux fatigués

Version du 28 décembre 2026

## 1. Objet du projet

Le projet génère des images réalistes de panneaux routiers usés, pour aider les conducteurs à
s'entraîner à les reconnaître.

Un panneau décoloré, rouillé, sale ou rayé se lit moins bien. Or les jeux de données publics
indiquent rarement l'état du panneau : GTSRB, notre base, ne l'annote pas. Il manque donc des
exemples variés et contrôlés pour l'entraînement.

- **Titre officiel :** Amélioration de la visibilité des panneaux routiers
- **Sous-titre :** Simulation de panneaux usés par fusion d'un Conditional GAN et d'un modèle de diffusion
- **Équipe :** groupe 1, Ouassim Derja et Badreddine Benhila
- **Remise :** 25 janvier 2027

## 2. Objectifs

**Question de recherche :** la combinaison d'un CGAN et d'un modèle de diffusion produit-elle des
panneaux usés aussi réalistes que la diffusion seule, pour un temps de calcul plus court ?

1. Simuler quatre types d'usure, chacun réglable de 0 (neuf) à 1 (très usé).
2. Entraîner un CGAN, un modèle de diffusion et un modèle hybride sur les mêmes données.
3. Comparer les trois modèles avec les mêmes mesures.
4. Vérifier si les images générées aident un classifieur à reconnaître de vrais panneaux usés.
5. Proposer un quiz où l'utilisateur s'entraîne sur des panneaux de plus en plus usés.

## 3. Périmètre

| Inclus | Exclu |
| --- | --- |
| Les 43 classes de panneaux de GTSRB | Les autres types de panneaux |
| Décoloration, rouille, saleté, rayures | Panneaux tordus, cassés ou cachés par la végétation |
| Images de 64 × 64 pixels | Haute résolution et vidéo |
| Quiz de démonstration | Application embarquée dans un véhicule |
| Test sur de vrais panneaux usés | Preuve d'un effet sur la conduite réelle |

## 4. Solution proposée

Le modèle hybride part d'un brouillon du CGAN, que la diffusion affine en moins d'étapes que si
elle partait de zéro.

```mermaid
flowchart TD
    A["<b>Demande</b><br/>photo propre, classe du panneau<br/>et quatre niveaux d'usure de 0 à 1"]
    A --> B["<b>CGAN seul</b><br/>place l'usure sur le panneau<br/>en un seul passage"]
    A --> C["<b>Hybride</b><br/>brouillon du CGAN,<br/>affiné par la diffusion"]
    A --> D["<b>Diffusion seule</b><br/>part d'un bruit pur,<br/>en plusieurs étapes"]
    B --> E["<b>Évaluation commune</b><br/>réalisme, sens conservé, contrôle,<br/>diversité, vitesse, utilité"]
    C --> E
    D --> E
    E --> F["<b>Quiz pour les conducteurs</b><br/>avec le modèle retenu"]
    style C stroke:#2a78d6,stroke-width:3px
```

Les modèles apprennent sur des paires (panneau propre, panneau usé). L'usure de ces paires est
créée par un simulateur, qui respecte la forme du panneau et l'éclairage de la photo. Les choix
techniques sont détaillés dans [methode.md](methode.md).

## 5. Exigences

**Ce que le système doit faire**

| Code | Exigence |
| --- | --- |
| F1 | Recevoir une photo de panneau, sa classe et quatre niveaux d'usure |
| F2 | Générer un panneau usé avec le CGAN, la diffusion ou l'hybride |
| F3 | Produire plusieurs usures différentes pour une même demande |
| F4 | Garder le sens du panneau et laisser le fond intact |
| F5 | Mesurer et comparer automatiquement les trois modèles |
| F6 | Proposer un quiz avec une difficulté progressive |

**Comment il doit le faire**

| Code | Exigence |
| --- | --- |
| Q1 | Résultats reproductibles : réglages et hasard fixés, code versionné |
| Q2 | Entraînement possible sur un GPU gratuit, avec reprise après une coupure |
| Q3 | Code testé, documenté et lisible en français |
| Q4 | Chaque chiffre du rapport vient d'une exécution enregistrée |

## 6. Données

GTSRB est la base du projet ; de vrais panneaux usés servent à vérifier que les modèles ne font pas
qu'imiter la simulation.

| Source | Volume | Rôle |
| --- | --- | --- |
| GTSRB, entraînement | 33 360 images | Apprentissage |
| GTSRB, validation | 5 849 images | Choix des réglages |
| GTSRB, test | 12 630 images | Résultats finaux uniquement |
| Panneaux abîmés repérés dans GTSRB | À annoter | Test réel, puis affinage si possible |
| Photos prises au Maroc | Environ 50 | Test final uniquement |

- La validation est séparée par panneau physique, car GTSRB contient une trentaine de photos de chacun.
- Une même image ne sert jamais à la fois à l'entraînement et au test.
- Les photos ne montrent ni visage ni plaque d'immatriculation.

## 7. Critères de réussite

Le projet est réussi si la question de recherche reçoit une réponse chiffrée, même si l'hybride
n'est pas le meilleur. Les cibles ci-dessous sont des propositions, à valider par l'équipe avant
l'évaluation finale.

| Critère | Mesure | Cible proposée |
| --- | --- | --- |
| Réalisme | FID et KID | Meilleurs que ceux du panneau laissé propre |
| Sens conservé | Classe reconnue par un classifieur indépendant | Au plus 5 points sous l'usure simulée |
| Contrôle | Erreur sur les niveaux d'usure | Au plus 1,5 fois celle de l'usure simulée |
| Diversité | Écart entre deux tirages | Au moins la moitié de celui de l'usure simulée |
| Vitesse | Temps par image | Hybride au moins 2 fois plus rapide que la diffusion |
| Utilité | Reconnaissance des vrais panneaux usés | Gain par rapport à un entraînement sans panneaux usés |

Chaque mesure finale est répétée trois fois et donnée avec sa moyenne et son écart-type.

## 8. Livrables et calendrier

Trois livrables sont demandés, et l'équipe y ajoute une démonstration.

| Livrable | Contenu | Support |
| --- | --- | --- |
| Code | Données, modèles, évaluation, tests, notebooks | GitHub, partagé avec le professeur |
| Rapport de synthèse | Plan du guide fourni par le professeur | Overleaf (LaTeX) |
| Présentation | Problème, méthode, résultats, limites | Diaporama préparé par l'équipe |
| Quiz (ajout) | Reconnaître des panneaux de plus en plus usés | Démonstration en direct |

```mermaid
gantt
    title Calendrier du 28 décembre 2026 au 25 janvier 2027
    dateFormat YYYY-MM-DD
    axisFormat %d/%m
    tickInterval 1week
    weekday monday
    Entraînement des modèles  :2026-12-28, 2027-01-11
    Photos de panneaux usés   :2026-12-28, 2027-01-11
    Évaluation, annotation    :2027-01-11, 2027-01-16
    Rapport et quiz           :2027-01-16, 2027-01-21
    Répétitions, corrections  :2027-01-21, 2027-01-24
    Remise prévue (24/01)     :milestone, 2027-01-24, 0d
    Date limite (25/01)       :milestone, crit, 2027-01-25, 0d
```

La préparation des données, la simulation de l'usure et le code des modèles et de l'évaluation sont
déjà faits.

## 9. Contraintes et risques

Le principal risque est que les modèles imitent seulement la simulation ; les vrais panneaux usés
servent à le vérifier.

| Risque | Conséquence | Réponse prévue |
| --- | --- | --- |
| Usure simulée peu réaliste | Résultats contestables | Test sur de vrais panneaux usés |
| Coupures ou limites du GPU gratuit | Entraînement incomplet | Images 64 × 64, sauvegardes, départ dès décembre |
| Le CGAN produit toujours la même usure | Peu de variété | Perte de diversité et mesure dédiée |
| L'hybride n'est pas meilleur | Hypothèse rejetée | Résultat présenté et expliqué tel quel |
| Trop peu de vrais panneaux usés | Conclusion fragile | Photos au Maroc et effectif indiqué dans le rapport |
| Annotations subjectives | Mesures biaisées | Double annotation et calcul de l'accord |

**Outils :** Python, PyTorch, Google Colab (GPU Tesla T4), GitHub et Overleaf.

## 10. Points à confirmer avec le professeur

- [ ] Nombre de pages et mode de remise du rapport
- [ ] Durée et date de la présentation
- [ ] Critères de notation
- [ ] Identifiant GitHub pour partager le code
- [ ] Règles sur l'usage et la déclaration des outils d'IA
