"""Empreintes utilisées comme clés de cache et pour la traçabilité."""

from __future__ import annotations

import hashlib
from pathlib import Path

_CHUNK = 1 << 20


def sha1_text(text: str) -> str:
    """Empreinte SHA-1 d'un texte (clé de cache des segments du module LLM)."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Empreinte SHA-256 d'un fichier, lu par blocs."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()
