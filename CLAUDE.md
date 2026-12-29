# Panneaux fatigués : consignes du projet

- Titre officiel : « Amélioration de la visibilité des panneaux routiers ». Sous-titre :
  « Simulation de panneaux usés par fusion d'un Conditional GAN et d'un modèle de diffusion ».
- Remise : 25 janvier 2027. Code sur GitHub, rapport LaTeX sur Overleaf, présentation.
- Code, commentaires, README et rapport en français simple.
- Architecture : CGAN conditionné par la classe et 4 niveaux d'usure, puis affinage par diffusion.
  Comparer CGAN seul, diffusion seule et hybride.
- Données : GTSRB en 64x64, validation séparée par pistes. Le test ne sert qu'à l'évaluation finale.
- Le cours sert aux notations et au vocabulaire ; les choix techniques viennent des articles.
- Aucun résultat inventé : chaque chiffre du rapport vient d'une exécution enregistrée.
- La présentation (PowerPoint) et le rapport ne sont pas mis dans ce dépôt public avant la remise.
- Commits : pas de ligne « Co-Authored-By » ni de lien de session.

Tests : `python -m pytest -q`. Données : `python scripts/preparer_donnees.py`.
