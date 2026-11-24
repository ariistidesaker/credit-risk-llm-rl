from __future__ import annotations

import pytest

from creditrl.utils.config import (
    SOURCE_KEY,
    ConfigError,
    apply_overrides,
    config_hash,
    deep_merge,
    get,
    load_config,
)


def test_deep_merge_merges_dicts_and_replaces_lists():
    base = {"a": {"x": 1, "y": 2}, "lst": [1, 2, 3], "keep": True}
    merged = deep_merge(base, {"a": {"y": 20, "z": 30}, "lst": [9]})
    assert merged == {"a": {"x": 1, "y": 20, "z": 30}, "lst": [9], "keep": True}
    assert base["a"] == {"x": 1, "y": 2}, "la base ne doit pas être modifiée"


def test_inheritance_chain(write_yaml):
    write_yaml("base.yaml", "seed: 0\nppo: {lr: 0.1, seeds: [0, 1, 2]}\ndata: {a: 1}\n")
    write_yaml("mid.yaml", "inherits: base.yaml\nppo: {lr: 0.2}\n")
    child = write_yaml("child.yaml", "inherits: mid.yaml\nppo: {seeds: [0]}\ndata: {b: 2}\n")
    cfg = load_config(child)
    assert cfg["ppo"] == {"lr": 0.2, "seeds": [0]}
    assert cfg["data"] == {"a": 1, "b": 2}
    assert "inherits" not in cfg
    assert cfg[SOURCE_KEY].endswith("child.yaml")


def test_inheritance_cycle_is_detected(write_yaml):
    write_yaml("a.yaml", "inherits: b.yaml\nx: 1\n")
    write_yaml("b.yaml", "inherits: a.yaml\ny: 2\n")
    with pytest.raises(ConfigError, match="cyclique"):
        load_config(write_yaml("c.yaml", "inherits: a.yaml\n"))


def test_missing_file_and_invalid_root(write_yaml, tmp_path):
    with pytest.raises(ConfigError, match="introuvable"):
        load_config(tmp_path / "absent.yaml")
    with pytest.raises(ConfigError, match="dictionnaire"):
        load_config(write_yaml("list.yaml", "- 1\n- 2\n"))


def test_overrides_are_parsed_as_yaml():
    cfg = apply_overrides({"ppo": {"lr": 0.1}}, ["ppo.lr=0.5", "ppo.seeds=[1, 2]", "new.key=texte"])
    assert cfg == {"ppo": {"lr": 0.5, "seeds": [1, 2]}, "new": {"key": "texte"}}


@pytest.mark.parametrize("bad", ["sans_egal", "=1", "a..b=1"])
def test_invalid_override(bad):
    with pytest.raises(ConfigError):
        apply_overrides({}, [bad])


def test_override_cannot_descend_into_scalar():
    with pytest.raises(ConfigError, match="section"):
        apply_overrides({"seed": 0}, ["seed.x=1"])


def test_get_dotted_key():
    cfg = {"data": {"split": {"train_end": "2010-12"}}}
    assert get(cfg, "data.split.train_end") == "2010-12"
    assert get(cfg, "data.absent", 42) == 42
    with pytest.raises(ConfigError, match="manquant"):
        get(cfg, "data.absent")


def test_config_hash_ignores_source_and_order():
    a = {"x": 1, "y": {"z": 2}, SOURCE_KEY: "/a.yaml"}
    b = {"y": {"z": 2}, "x": 1, SOURCE_KEY: "/b.yaml"}
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash({"x": 2, "y": {"z": 2}})


def test_project_configs_load(configs_dir):
    default = load_config(configs_dir / "default.yaml")
    smoke = load_config(configs_dir / "smoke.yaml")
    assert default["data"]["synthetic"] is False
    assert smoke["data"]["synthetic"] is True
    # smoke hérite des valeurs non redéfinies...
    assert smoke["env"] == default["env"]
    assert smoke["ppo"]["lr"] == default["ppo"]["lr"]
    # ... et sépare ses dossiers de ceux des données réelles.
    for key in ("raw", "interim", "processed", "artifacts"):
        assert smoke["paths"][key] != default["paths"][key]
