# Choix techniques

## Problème

À partir d'une photo de panneau propre `x`, de sa classe `c` et de quatre niveaux d'usure `n`,
on veut générer des panneaux usés `y` variés, réalistes et toujours de la même classe.

## CGAN

- **Générateur** : U-Net qui reçoit la photo, un bruit `z` et la condition `(c, n)`. Il prédit une
  modification de la photo (traduction d'image à image, comme Pix2Pix : Isola et al., 2017).
- **Discriminateur** : PatchGAN sur le couple (usé, propre), avec projection de la condition
  (Miyato et Koyama, 2018) et normalisation spectrale (Miyato et al., 2018). Il estime aussi `n`.
- **Pertes** : adversariale (charnière, ou non saturante en option), L1, niveaux d'usure, diversité.
- **Mode collapse** : deux bruits `z` doivent donner deux usures différentes. L'écart attendu est
  mesuré sur les données, type d'usure par type d'usure (idée proche de Mao et al., 2019).

## Diffusion

`x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps`, avec `T = 1000`.

- **Condition** : la photo propre est concaténée à `x_t` ; `(c, n)` et `t` modulent le U-Net.
- **Planning cosinus** (Nichol et Dhariwal, 2021) et **cible v** (Salimans et Ho, 2022).
  Le planning linéaire et la prédiction du bruit `eps` de DDPM (Ho et al., 2020) restent
  disponibles pour comparer.
- **Échantillonnage** : DDIM (Song et al., 2021), ou DDPM avec `eta = 1`.
- **Dans l'espace des pixels** : à 64x64, l'espace latent (LDM) apporterait peu et
  l'autoencodeur risquerait d'effacer les rayures fines.

## Hybride

Le CGAN produit un brouillon en un seul passage. On le bruite jusqu'à `t = force x T`, puis la
diffusion le débruite (principe de SDEdit, Meng et al., 2022). On part donc plus près du
résultat, avec moins d'étapes qu'une diffusion complète. `force = 0` redonne le CGAN et
`force = 1` revient presque à la diffusion seule : on étudiera les valeurs intermédiaires.

L'hypothèse à vérifier : une qualité proche de la diffusion, pour un temps de calcul réduit.
