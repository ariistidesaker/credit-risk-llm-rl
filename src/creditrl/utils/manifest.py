"""Manifestes JSON de traçabilité.

Chaque étape du pipeline écrit ``manifest_<etape>.json``, qui relie ses
artefacts à la configuration, à la version du code (commit Git), aux
versions des bibliothèques et à la graine. Les statistiques clés qui y sont
enregistrées alimentent ensuite les tableaux du mémoire.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from creditrl import __version__
from creditrl.utils.config import config_hash
from creditrl.utils.fileio import atomic_write_text
from creditrl.utils.hashing import sha256_file

TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "pyarrow",
    "PyYAML",
    "typer",
    "pydantic",
    "scikit-learn",
    "xgboost",
    "scipy",
    "torch",
    "transformers",
    "sentence-transformers",
    "gymnasium",
    "torchrl",
    "tensordict",
    "fastapi",
)


def git_info(cwd: str | Path | None = None) -> dict[str, Any]:
    """Commit courant et présence de modifications non commitées."""

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()

    try:
        commit = run("rev-parse", "HEAD")
        dirty = bool(run("status", "--porcelain"))
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def library_versions() -> dict[str, str]:
    """Versions des bibliothèques suivies qui sont installées."""
    versions = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _json_default(value: Any) -> Any:
    """Convertit les types NumPy et Path en types JSON natifs."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def write_manifest(
    step: str,
    cfg: dict[str, Any],
    out_dir: str | Path,
    outputs: list[Path] | tuple[Path, ...] = (),
    stats: dict[str, Any] | None = None,
    status: str = "ok",
    extra: dict[str, Any] | None = None,
) -> Path:
    """Écrit ``<out_dir>/manifest_<step>.json`` et renvoie son chemin."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = []
    for output in outputs:
        path = Path(output)
        if path.is_file():
            files.append(
                {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
        else:
            files.append({"path": str(path), "missing": True})

    manifest = {
        "step": step,
        "status": status,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "creditrl_version": __version__,
        "git": git_info(Path(__file__).resolve().parent),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": cfg.get("seed"),
        "config_sha256": config_hash(cfg),
        "config": cfg,
        "libraries": library_versions(),
        "outputs": files,
        "stats": stats or {},
        **(extra or {}),
    }
    path = out_dir / f"manifest_{step}.json"
    text = json.dumps(manifest, indent=2, ensure_ascii=False, default=_json_default) + "\n"
    atomic_write_text(path, text)
    return path
