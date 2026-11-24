"""Le générateur doit produire des fichiers au format exact des fichiers réels."""

from __future__ import annotations

from collections import defaultdict

import pytest

from creditrl.data import layout, synthetic
from creditrl.data.beigebook_files import parse_manual_filename
from creditrl.utils.config import ConfigError
from creditrl.utils.months import parse_month

YEARS = [2006, 2007]
END_T = parse_month("2015-12")


@pytest.fixture(scope="module")
def freddie(tmp_path_factory):
    out = tmp_path_factory.mktemp("freddie")
    files, stats = synthetic.generate_freddie(out, YEARS, loans_per_year=200, end_t=END_T, seed=0)
    return out, files, stats


def _read(path):
    return [line.split(layout.SEPARATOR) for line in path.read_text(encoding="utf-8").splitlines()]


def test_files_have_layout_width_and_no_header(freddie):
    out, files, _ = freddie
    assert {f.name for f in files} == {
        layout.origination_filename(y) for y in YEARS
    } | {layout.performance_filename(y) for y in YEARS}
    for year in YEARS:
        orig = _read(out / layout.origination_filename(year))
        perf = _read(out / layout.performance_filename(year))
        assert len(orig) == 200
        assert all(len(r) == layout.n_fields(layout.ORIGINATION_FIELDS) for r in orig)
        assert all(len(r) == layout.n_fields(layout.PERFORMANCE_FIELDS) for r in perf)
        # Pas d'en-tête : le premier champ est un score numérique.
        assert orig[0][layout.ORIGINATION_FIELDS["credit_score"]].isdigit()


def test_performance_rows_are_consistent(freddie):
    out, _, stats = freddie
    pos = layout.PERFORMANCE_FIELDS
    for year in YEARS:
        orig_ids = {r[layout.ORIGINATION_FIELDS["loan_seq_number"]] for r in _read(out / layout.origination_filename(year))}
        by_loan = defaultdict(list)
        for row in _read(out / layout.performance_filename(year)):
            by_loan[row[pos["loan_seq_number"]]].append(row)
        assert by_loan.keys() <= orig_ids

        for rows in by_loan.values():
            periods = [int(r[pos["period"]]) for r in rows]
            assert periods == sorted(periods) and len(set(periods)) == len(periods)
            assert max(periods) <= 201512
            zb_rows = [i for i, r in enumerate(rows) if r[pos["zero_balance_code"]]]
            # Au plus une sortie, et c'est la dernière ligne du prêt.
            assert len(zb_rows) <= 1
            if zb_rows:
                assert zb_rows[0] == len(rows) - 1
                last = rows[-1]
                code = last[pos["zero_balance_code"]]
                assert code in layout.ZERO_BALANCE_CODES
                assert float(last[pos["current_upb"]]) == 0.0
                if layout.ZERO_BALANCE_CODES[code][0] == "default_loss":
                    assert float(last[pos["actual_loss"]]) < 0  # convention : perte négative
                if code == "09":  # reprise du bien le mois précédent
                    assert rows[-2][pos["delinquency_status"]] == layout.DELINQUENCY_REO

    outcomes = stats["outcomes"]
    assert stats["n_loans"] == 400
    assert outcomes.get("default_loss", 0) > 0, "les cohortes 2006-2007 doivent connaître des défauts"
    assert outcomes.get("prepaid", 0) > 0


def test_generation_is_deterministic(tmp_path):
    a, _ = synthetic.generate_freddie(tmp_path / "a", [2007], 50, END_T, seed=1)
    b, _ = synthetic.generate_freddie(tmp_path / "b", [2007], 50, END_T, seed=1)
    c, _ = synthetic.generate_freddie(tmp_path / "c", [2007], 50, END_T, seed=2)
    assert [f.read_bytes() for f in a] == [f.read_bytes() for f in b]
    assert [f.read_bytes() for f in a] != [f.read_bytes() for f in c]


def test_beigebook_follows_manual_dropbox_convention(tmp_path):
    files, stats = synthetic.generate_beigebook(tmp_path, 2008, 2009, seed=0)
    assert len(files) == stats["n_documents"] == 2 * 8 * 12
    for path in files:
        pub_date, district = parse_manual_filename(path)
        assert 2008 <= pub_date.year <= 2009 and 1 <= district <= 12
        assert path.read_text(encoding="utf-8").startswith("Federal Reserve Bank of")


def test_beigebook_tone_follows_macro_stress(tmp_path):
    """Les textes doivent porter un signal : plus négatifs pendant la crise."""
    _, calm = synthetic.generate_beigebook(tmp_path / "calm", 2004, 2004, seed=0)
    _, crisis = synthetic.generate_beigebook(tmp_path / "crisis", 2009, 2009, seed=0)
    neg = lambda s: s["sector_tones"].get("negative", 0) / sum(s["sector_tones"].values())  # noqa: E731
    assert neg(crisis) > neg(calm) + 0.3


def test_run_refuses_real_data_configuration():
    with pytest.raises(ConfigError, match="Refus"):
        synthetic.run({"seed": 0, "data": {"synthetic": False}})
