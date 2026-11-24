"""Rattachement de chaque État au district de la Réserve fédérale (1 à 12).

Un prêt est associé aux rapports du Beige Book du district de l'État où se
situe le bien financé. Certains États sont partagés entre deux districts : on
retient alors le district PRINCIPAL (choix annoncé au chapitre 6), listé dans
SPLIT_STATES pour être documenté en annexe.

⚠️ À vérifier : le district principal des États partagés (SPLIT_STATES).
"""

from __future__ import annotations

DISTRICT_NAMES: dict[int, str] = {
    1: "Boston",
    2: "New York",
    3: "Philadelphia",
    4: "Cleveland",
    5: "Richmond",
    6: "Atlanta",
    7: "Chicago",
    8: "St. Louis",
    9: "Minneapolis",
    10: "Kansas City",
    11: "Dallas",
    12: "San Francisco",
}

STATE_TO_DISTRICT: dict[str, int] = {
    # 1 - Boston
    "CT": 1, "ME": 1, "MA": 1, "NH": 1, "RI": 1, "VT": 1,
    # 2 - New York
    "NY": 2, "NJ": 2, "PR": 2, "VI": 2,
    # 3 - Philadelphia
    "PA": 3, "DE": 3,
    # 4 - Cleveland
    "OH": 4, "KY": 4,
    # 5 - Richmond
    "VA": 5, "MD": 5, "DC": 5, "NC": 5, "SC": 5, "WV": 5,
    # 6 - Atlanta
    "GA": 6, "FL": 6, "AL": 6, "TN": 6, "LA": 6, "MS": 6,
    # 7 - Chicago
    "IL": 7, "IN": 7, "IA": 7, "MI": 7, "WI": 7,
    # 8 - St. Louis
    "AR": 8, "MO": 8,
    # 9 - Minneapolis
    "MN": 9, "MT": 9, "ND": 9, "SD": 9,
    # 10 - Kansas City
    "CO": 10, "KS": 10, "NE": 10, "OK": 10, "WY": 10, "NM": 10,
    # 11 - Dallas
    "TX": 11,
    # 12 - San Francisco
    "AK": 12, "AZ": 12, "CA": 12, "HI": 12, "ID": 12, "NV": 12,
    "OR": 12, "UT": 12, "WA": 12, "GU": 12,
}

# États partagés entre deux districts : district retenu ici -> autre district concerné.
SPLIT_STATES: dict[str, tuple[int, int]] = {
    "NJ": (2, 3),
    "PA": (3, 4),
    "KY": (4, 8),
    "WV": (5, 4),
    "TN": (6, 8),
    "LA": (6, 11),
    "MS": (6, 8),
    "IL": (7, 8),
    "IN": (7, 8),
    "MI": (7, 9),
    "WI": (7, 9),
    "MO": (8, 10),
    "NM": (10, 11),
}


def district_of(state: str) -> int | None:
    """District de la Réserve fédérale d'un État (code postal à 2 lettres), None si inconnu."""
    return STATE_TO_DISTRICT.get(state.strip().upper()) if state else None
