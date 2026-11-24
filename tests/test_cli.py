from __future__ import annotations

import json

from typer.testing import CliRunner

from creditrl.cli import app
from creditrl.pipeline import PIPELINE_ORDER

runner = CliRunner()


def test_help_lists_every_step():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for name in ("synth", "all", "info", *PIPELINE_ORDER):
        assert name in result.output


def test_info_shows_resolved_config(configs_dir):
    result = runner.invoke(app, ["info", "-c", str(configs_dir / "smoke.yaml"), "--set", "seed=7"])
    assert result.exit_code == 0, result.output
    assert "seed: 7" in result.output
    assert "synthetic: true" in result.output


def test_bad_config_exits_with_code_2(tmp_path):
    result = runner.invoke(app, ["info", "-c", str(tmp_path / "absent.yaml")])
    assert result.exit_code == 2


def test_smoke_pipeline_runs_end_to_end(configs_dir, tmp_path):
    """Critère de fin de Phase 0 : `creditrl all` sur smoke va jusqu'au bout."""
    result = runner.invoke(
        app,
        [
            "all",
            "-c", str(configs_dir / "smoke.yaml"),
            "--set", f"paths.root={tmp_path}",
            "--set", "data.loans_per_year=20",
            "--set", "data.origination_years=[2007]",
            "--set", "text.beigebook_years=[2008, 2008]",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output

    manifests = tmp_path / "artifacts/smoke/manifests"
    names = {p.stem.removeprefix("manifest_") for p in manifests.glob("manifest_*.json")}
    assert names == {"synth", *PIPELINE_ORDER}

    synth = json.loads((manifests / "manifest_synth.json").read_text(encoding="utf-8"))
    assert synth["status"] == "ok"
    assert synth["stats"]["freddie"]["n_loans"] == 20
    assert (tmp_path / "data/smoke/raw/freddie/sample_orig_2007.txt").is_file()
    assert len(list((tmp_path / "data/smoke/raw/beigebook_manual").glob("*.txt"))) == 8 * 12

    prepare = json.loads((manifests / "manifest_prepare.json").read_text(encoding="utf-8"))
    assert prepare["status"] == "ok"
    assert prepare["stats"]["n_loans"] == 20
    assert (tmp_path / "data/smoke/interim/panel.parquet").is_file()

    features = json.loads((manifests / "manifest_features.json").read_text(encoding="utf-8"))
    assert features["status"] == "not_implemented"


def test_train_ppo_option_is_recorded(configs_dir, tmp_path):
    result = runner.invoke(
        app,
        ["train-ppo", "-c", str(configs_dir / "smoke.yaml"), "--set", f"paths.root={tmp_path}", "--structured-only"],
    )
    assert result.exit_code == 0, result.output
    manifest = json.loads((tmp_path / "artifacts/smoke/manifests/manifest_train-ppo.json").read_text())
    assert manifest["options"] == {"structured_only": True}


def test_synth_refuses_real_config_and_stops(configs_dir, tmp_path):
    result = runner.invoke(app, ["synth", "-c", str(configs_dir / "default.yaml"), "--set", f"paths.root={tmp_path}"])
    assert result.exit_code == 1
    manifest = json.loads((tmp_path / "artifacts/manifests/manifest_synth.json").read_text())
    assert manifest["status"] == "error"
    assert "Refus" in manifest["message"]
