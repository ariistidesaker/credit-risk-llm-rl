"""Indice mensuel continu : t = 12 * année + (mois - 1).

Tout le pipeline raisonne en mois entiers ; cet indice rend triviaux les
décalages (t - 2 pour le décalage d'information), les fenêtres de découpage et
l'alignement des textes sur les mois.
"""

from __future__ import annotations


def month_index(year: int, month: int) -> int:
    if not 1 <= month <= 12:
        raise ValueError(f"Mois invalide : {month}")
    return 12 * year + (month - 1)


def from_index(t: int) -> tuple[int, int]:
    return t // 12, t % 12 + 1


def parse_month(value: str | int) -> int:
    """Accepte "2010-12", "201012" ou 201012."""
    text = str(value).strip()
    if "-" in text:
        year, month = text.split("-", 1)
    elif len(text) == 6 and text.isdigit():
        year, month = text[:4], text[4:]
    else:
        raise ValueError(f"Format de mois non reconnu : {value!r} (attendu AAAA-MM ou AAAAMM)")
    return month_index(int(year), int(month))


def to_yyyymm(t: int) -> str:
    year, month = from_index(t)
    return f"{year:04d}{month:02d}"


def to_iso(t: int) -> str:
    year, month = from_index(t)
    return f"{year:04d}-{month:02d}"
