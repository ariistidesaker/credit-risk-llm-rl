"""Verrou d'exécution : jamais deux ``creditrl`` sur les mêmes dossiers en même temps.

Le verrou est un ``flock`` exclusif sur ``<artifacts>/creditrl.lock``. Il est
libéré automatiquement par le système à la fin du processus, même en cas de
plantage ou d'arrêt brutal : pas de verrou « oublié » à supprimer à la main.
Les configurations ``default`` et ``smoke`` ayant des dossiers d'artefacts
différents, elles peuvent tourner en parallèle sans risque.

``fcntl`` existe sous macOS et Linux (WSL compris), les systèmes du projet.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

LOCK_FILENAME = "creditrl.lock"


class PipelineLockedError(RuntimeError):
    """Un autre processus ``creditrl`` utilise déjà ces dossiers."""


def _holder(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8") or "{}")
    except (OSError, json.JSONDecodeError):
        return {}


@contextmanager
def pipeline_lock(artifacts_dir: str | Path, command: str = "") -> Iterator[None]:
    """Prend le verrou ou lève ``PipelineLockedError`` immédiatement (aucune attente)."""
    path = Path(artifacts_dir) / LOCK_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = _holder(path)
            raise PipelineLockedError(
                f"Un autre processus creditrl utilise déjà {path.parent} "
                f"(PID {holder.get('pid', '?')}, commande « {holder.get('command', '?')} », "
                f"démarrée à {holder.get('started_at', '?')}). Attendez sa fin ou arrêtez-le."
            ) from None
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({
            "pid": os.getpid(),
            "command": command or " ".join(sys.argv),
            "started_at": datetime.now().isoformat(timespec="seconds"),
        }))
        handle.flush()
        yield
    finally:
        handle.close()  # libère le verrou
