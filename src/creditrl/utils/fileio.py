"""Écriture atomique : un fichier est soit l'ancienne version, soit la nouvelle.

On écrit dans un fichier temporaire du MÊME dossier, puis on le renomme
(``os.replace`` est atomique sur un même système de fichiers). Une
interruption, une erreur ou une écriture concurrente ne laisse donc jamais
de fichier à moitié écrit, comme le manifeste corrompu du 24/11/2026.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_path(path: str | Path) -> Iterator[Path]:
    """Fournit un chemin temporaire ; il remplace ``path`` seulement si le bloc réussit.

    Exemple : ``with atomic_path(out) as tmp: df.to_parquet(tmp)``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> None:
    with atomic_path(path) as tmp:
        tmp.write_text(text, encoding=encoding)
