from __future__ import annotations

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def configs_dir() -> Path:
    return PROJECT_ROOT / "configs"


@pytest.fixture
def write_yaml(tmp_path: Path):
    """Écrit un fichier YAML dans tmp_path et renvoie son chemin."""

    def _write(name: str, content: str) -> Path:
        path = tmp_path / name
        path.write_text(content, encoding="utf-8")
        return path

    return _write
