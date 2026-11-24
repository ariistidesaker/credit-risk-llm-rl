"""Résolution des chemins du projet à partir de la configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Paths:
    """Répertoires de travail d'une expérience.

    Les chemins relatifs de la section ``paths`` sont résolus par rapport à
    ``paths.root`` (par défaut, le répertoire courant).
    """

    root: Path
    raw: Path
    interim: Path
    processed: Path
    artifacts: Path

    @property
    def manifests(self) -> Path:
        return self.artifacts / "manifests"

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> Paths:
        section = cfg.get("paths", {})
        root = Path(section.get("root", ".")).expanduser().resolve()

        def resolve(key: str, default: str) -> Path:
            path = Path(section.get(key, default)).expanduser()
            return path if path.is_absolute() else root / path

        return cls(
            root=root,
            raw=resolve("raw", "data/raw"),
            interim=resolve("interim", "data/interim"),
            processed=resolve("processed", "data/processed"),
            artifacts=resolve("artifacts", "artifacts"),
        )
