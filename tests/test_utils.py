from __future__ import annotations

import json

import numpy as np
import pytest

from creditrl.data.districts import DISTRICT_NAMES, SPLIT_STATES, STATE_TO_DISTRICT, district_of
from creditrl.utils.hashing import sha1_text, sha256_file
from creditrl.utils.manifest import write_manifest
from creditrl.utils.months import from_index, month_index, parse_month, to_iso, to_yyyymm
from creditrl.utils.paths import Paths
from creditrl.utils.seeding import make_rng

# --- Mois ------------------------------------------------------------------- #


def test_month_index_roundtrip_and_formats():
    t = month_index(2010, 12)
    assert from_index(t) == (2010, 12)
    assert month_index(2011, 1) == t + 1
    assert parse_month("2010-12") == parse_month("201012") == parse_month(201012) == t
    assert to_yyyymm(t) == "201012"
    assert to_iso(t) == "2010-12"


@pytest.mark.parametrize("bad", ["2010", "2010/12", "abc", "2010-13"])
def test_parse_month_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        parse_month(bad)


# --- Districts -------------------------------------------------------------- #

US_STATES_AND_DC = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL",
    "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE",
    "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD",
    "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
}  # fmt: skip


def test_every_state_has_a_valid_district():
    assert US_STATES_AND_DC <= STATE_TO_DISTRICT.keys()
    assert set(STATE_TO_DISTRICT.values()) == set(DISTRICT_NAMES) == set(range(1, 13))


def test_split_states_use_their_principal_district():
    for state, (principal, other) in SPLIT_STATES.items():
        assert STATE_TO_DISTRICT[state] == principal
        assert principal != other


def test_district_of():
    assert district_of(" ca ") == 12
    assert district_of("ZZ") is None
    assert district_of("") is None


# --- Graines ---------------------------------------------------------------- #


def test_make_rng_is_deterministic_and_keyed():
    a = make_rng(0, "freddie", 2007).random(5)
    assert np.array_equal(a, make_rng(0, "freddie", 2007).random(5))
    assert not np.array_equal(a, make_rng(0, "freddie", 2008).random(5))
    assert not np.array_equal(a, make_rng(1, "freddie", 2007).random(5))


# --- Empreintes et manifestes ----------------------------------------------- #


def test_hashes(tmp_path):
    assert sha1_text("abc") == "a9993e364706816aba3e25717850c26c9cd0d89d"
    path = tmp_path / "f.txt"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_write_manifest(tmp_path):
    out = tmp_path / "out.txt"
    out.write_text("données", encoding="utf-8")
    cfg = {"seed": 3, "x": {"y": 1}}
    path = write_manifest("demo", cfg, tmp_path / "m", outputs=[out, tmp_path / "absent"], stats={"n": 2})
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "manifest_demo.json"
    assert manifest["step"] == "demo" and manifest["status"] == "ok" and manifest["seed"] == 3
    assert manifest["config"] == cfg and len(manifest["config_sha256"]) == 64
    assert manifest["outputs"][0]["sha256"] == sha256_file(out)
    assert manifest["outputs"][1]["missing"] is True
    assert manifest["stats"] == {"n": 2}
    assert "numpy" in manifest["libraries"]
    assert set(manifest["git"]) == {"commit", "dirty"}


# --- Chemins ---------------------------------------------------------------- #


def test_paths_resolve_relative_to_root(tmp_path):
    paths = Paths.from_config({"paths": {"root": str(tmp_path), "raw": "r", "artifacts": "/abs/art"}})
    assert paths.raw == tmp_path / "r"
    assert paths.interim == tmp_path / "data/interim"
    assert str(paths.artifacts) == "/abs/art"
    assert paths.manifests == paths.artifacts / "manifests"
