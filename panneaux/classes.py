"""Noms français et formes des 43 classes de GTSRB."""

NOMS = [
    "Limite 20 km/h", "Limite 30 km/h", "Limite 50 km/h", "Limite 60 km/h",
    "Limite 70 km/h", "Limite 80 km/h", "Fin de limite 80 km/h", "Limite 100 km/h",
    "Limite 120 km/h", "Dépassement interdit", "Dépassement interdit aux poids lourds",
    "Priorité à la prochaine intersection", "Route prioritaire", "Cédez le passage",
    "Stop", "Circulation interdite", "Interdit aux poids lourds", "Sens interdit",
    "Danger", "Virage à gauche", "Virage à droite", "Succession de virages",
    "Chaussée déformée", "Chaussée glissante", "Chaussée rétrécie à droite", "Travaux",
    "Feux tricolores", "Passage piétons", "Passage d'enfants", "Passage de cyclistes",
    "Neige ou verglas", "Passage d'animaux sauvages", "Fin d'interdictions",
    "Tourner à droite", "Tourner à gauche", "Tout droit", "Tout droit ou à droite",
    "Tout droit ou à gauche", "Contourner par la droite", "Contourner par la gauche",
    "Sens giratoire", "Fin d'interdiction de dépasser",
    "Fin d'interdiction de dépasser (poids lourds)",
]
NB_CLASSES = len(NOMS)


def forme(classe: int) -> str:
    """Forme géométrique du panneau : elle sert à limiter l'usure au panneau."""
    if classe == 11 or 18 <= classe <= 31:
        return "triangle"
    return {12: "losange", 13: "triangle_inverse", 14: "octogone"}.get(classe, "cercle")
