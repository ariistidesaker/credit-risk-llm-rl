"""Convention de nommage du dossier de dépôt manuel du Beige Book.

`data/raw/beigebook_manual/` permet de compléter à la main les rapports que la
collecte automatique (Phase 2) n'a pas pu obtenir. Un fichier = un rapport
de district, en texte brut :

    <date de publication AAAA-MM-JJ>_<district sur 2 chiffres>.txt
    ex. 2008-04-16_12.txt  -> rapport du 16 avril 2008, district de San Francisco

Le générateur synthétique écrit dans ce même format, ce qui permet de tester
la Phase 2 sans réseau.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

MANUAL_DIRNAME = "beigebook_manual"
_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{2})\.txt$")


def manual_filename(pub_date: date, district: int) -> str:
    if not 1 <= district <= 12:
        raise ValueError(f"District invalide : {district}")
    return f"{pub_date.isoformat()}_{district:02d}.txt"


def parse_manual_filename(path: str | Path) -> tuple[date, int]:
    """Renvoie (date de publication, district) ; lève ValueError si le nom est mal formé."""
    match = _PATTERN.match(Path(path).name)
    if not match:
        raise ValueError(f"Nom de fichier Beige Book non conforme : {Path(path).name}")
    district = int(match.group(2))
    if not 1 <= district <= 12:
        raise ValueError(f"District invalide dans {Path(path).name}")
    return date.fromisoformat(match.group(1)), district
