"""Garde-fous : verrou d'exécution et écriture atomique."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from creditrl.cli import LOCKED_EXIT_CODE, app
from creditrl.utils.fileio import atomic_path, atomic_write_text
from creditrl.utils.lock import LOCK_FILENAME, PipelineLockedError, pipeline_lock
from creditrl.utils.manifest import write_manifest

# --- Écriture atomique ------------------------------------------------------ #


def test_atomic_write_replaces_file_and_leaves_no_temp(tmp_path):
    path = tmp_path / "f.json"
    atomic_write_text(path, "v1")
    atomic_write_text(path, "v2")
    assert path.read_text() == "v2"
    assert [p.name for p in tmp_path.iterdir()] == ["f.json"]


def test_failed_write_keeps_previous_version(tmp_path):
    path = tmp_path / "f.json"
    path.write_text("ancienne version")
    with pytest.raises(RuntimeError), atomic_path(path) as tmp:
        tmp.write_text("début d'écriture…")
        raise RuntimeError("interruption")
    assert path.read_text() == "ancienne version"
    assert [p.name for p in tmp_path.iterdir()] == ["f.json"]


def test_manifest_is_always_valid_json(tmp_path):
    for i in range(3):
        write_manifest("demo", {"seed": i}, tmp_path, stats={"i": i})
    manifest = json.loads((tmp_path / "manifest_demo.json").read_text())
    assert manifest["stats"] == {"i": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["manifest_demo.json"]


# --- Verrou ------------------------------------------------------------------ #


def test_second_lock_on_same_directory_is_refused(tmp_path):
    with pipeline_lock(tmp_path, command="creditrl beigebook"):
        with pytest.raises(PipelineLockedError, match="creditrl beigebook"):
            with pipeline_lock(tmp_path):
                pass
    with pipeline_lock(tmp_path):  # libéré à la sortie du bloc
        pass


def test_lock_released_on_error(tmp_path):
    with pytest.raises(ValueError), pipeline_lock(tmp_path):
        raise ValueError("plantage d'une étape")
    with pipeline_lock(tmp_path):
        pass


def test_lock_is_per_directory(tmp_path):
    with pipeline_lock(tmp_path / "artifacts"), pipeline_lock(tmp_path / "artifacts/smoke"):
        pass  # default et smoke peuvent tourner en parallèle


def test_lock_held_by_another_process(tmp_path):
    """Cas réel : un autre processus creditrl tient le verrou."""
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import sys, time; from creditrl.utils.lock import pipeline_lock\n"
         f"with pipeline_lock({str(tmp_path)!r}, command='creditrl all'):\n"
         "    print('pris', flush=True); time.sleep(30)"],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        assert holder.stdout.readline().strip() == "pris"
        with pytest.raises(PipelineLockedError, match=rf"PID {holder.pid}.*creditrl all"):
            with pipeline_lock(tmp_path):
                pass
    finally:
        holder.kill()
        holder.wait()
    with pipeline_lock(tmp_path):  # libéré par le système à la mort du processus
        pass


def test_cli_refuses_to_run_while_locked(configs_dir, tmp_path):
    artifacts = tmp_path / "artifacts/smoke"
    runner = CliRunner()
    args = ["prepare", "-c", str(configs_dir / "smoke.yaml"), "--set", f"paths.root={tmp_path}"]
    with pipeline_lock(artifacts, command="creditrl all"):
        result = runner.invoke(app, args)
    assert result.exit_code == LOCKED_EXIT_CODE
    assert "Un autre processus creditrl" in result.output
    assert (artifacts / LOCK_FILENAME).is_file()
    assert not (artifacts / "manifests").exists(), "aucune étape ne doit avoir tourné"
