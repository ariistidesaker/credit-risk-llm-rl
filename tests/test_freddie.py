"""Phase 1 : prêts construits à la main, issue par issue.

Fenêtres : apprentissage ≤ 2010-12, validation ≤ 2012-12, test ≤ 2015-12 ;
défaut = 3 mois de retard ; horizon de l'étiquette = 12 mois.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from creditrl.data import freddie, layout
from creditrl.utils.config import ConfigError
from creditrl.utils.months import parse_month

T = parse_month


def _line(fields: dict[str, int], values: dict[str, object], extra_fields: int = 0) -> str:
    row = [""] * (layout.n_fields(fields) + extra_fields)
    for name, value in values.items():
        row[fields[name]] = str(value)
    return layout.SEPARATOR.join(row)


def _months(start: str, end: str) -> list[str]:
    a, b = T(start), T(end)
    return [f"{t // 12:04d}{t % 12 + 1:02d}" for t in range(a, b + 1)]


def _perf(loan: str, period: str, status: str = "0", upb: float = 100_000, **extra: object) -> str:
    values = {"loan_seq_number": loan, "period": period, "current_upb": upb, "delinquency_status": status,
              "loan_age": 1, "remaining_months": 300, **extra}  # fmt: skip
    return _line(layout.PERFORMANCE_FIELDS, values)


def _orig(loan: str, credit_score: object = 720, state: str = "CA") -> str:
    values = {"loan_seq_number": loan, "credit_score": credit_score, "first_payment_date": "200803",
              "dti": 35, "ltv": 80, "cltv": 80, "orig_upb": 100_000, "orig_rate": "6.000",
              "orig_term": 360, "num_borrowers": 2, "property_state": state, "occupancy": "P",
              "channel": "R", "property_type": "SF", "loan_purpose": "P", "first_time_homebuyer": "N",
              "mi_pct": 0, "num_units": 1}  # fmt: skip
    # Deux champs en plus en fin de ligne : les versions récentes en ajoutent.
    return _line(layout.ORIGINATION_FIELDS, values, extra_fields=2)


def _scenario() -> list[str]:
    rows: list[str] = []
    # A : défaut par retard de 3 mois en 2009-09, reprise puis cession avec perte.
    statuses = ["0"] * 6 + ["1", "2", "3", "4", "5", "6"]
    rows += [_perf("A", m, s) for m, s in zip(_months("2009-01", "2009-12"), statuses, strict=True)]
    rows += [_perf("A", "201001", "RA"),
             _perf("A", "201002", "RA", upb=0, zero_balance_code="09", actual_loss=-50_000)]  # fmt: skip
    # B : remboursé en 2011-03.
    rows += [_perf("B", m) for m in _months("2010-06", "2011-02")]
    rows += [_perf("B", "201103", upb=0, zero_balance_code="01")]
    # C : censure (rachat) en 2009-06.
    rows += [_perf("C", m) for m in _months("2009-01", "2009-05")]
    rows += [_perf("C", "200906", upb=0, zero_balance_code="06")]
    # D : actif jusqu'à la fin, statut manquant en 2013-05, modifié en 2014-01,
    #     plus une ligne au-delà de la fin d'observation (2016-01) à ignorer.
    for m in _months("2013-01", "2016-01"):
        status = "" if m == "201305" else "0"
        rows.append(_perf("D", m, status, modification_flag="Y" if m == "201401" else ""))
    # E : reprise du bien (RA) sans passer par 3 mois de retard ; perte inconnue.
    rows += [_perf("E", "200901"), _perf("E", "200902", "1", upb=90_000), _perf("E", "200903", "RA", upb=90_000)]
    # F : défaut en 2010-10, dans la fenêtre d'apprentissage.
    rows += [_perf("F", m, s) for m, s in zip(_months("2010-01", "2010-10"), ["0"] * 7 + ["1", "2", "3"], strict=True)]
    # G : défaut en 2011-03 (validation), suivi depuis l'apprentissage.
    rows += [_perf("G", m, s) for m, s in zip(_months("2010-06", "2011-03"), ["0"] * 7 + ["1", "2", "3"], strict=True)]
    return rows


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("prepare")
    raw = root / "data/raw" / layout.RAW_DIRNAME
    raw.mkdir(parents=True)
    ids = ["A", "B", "C", "D", "E", "F", "G"]
    (raw / layout.origination_filename(2008)).write_text(
        "\n".join(_orig(i, credit_score="9999" if i == "B" else 720) for i in ids) + "\n", encoding="utf-8"
    )
    (raw / layout.performance_filename(2008)).write_text("\n".join(_scenario()) + "\n", encoding="utf-8")
    cfg = {
        "seed": 0,
        "paths": {"root": str(root)},
        "data": {
            "origination_years": [2008], "loans_per_year": 100, "observation_end": "2015-12",
            "default_dpd_months": 3, "label_horizon": 12, "lgd_fallback": 0.35,
            "split": {"train_end": "2010-12", "val_end": "2012-12", "test_end": "2015-12"},
        },
    }  # fmt: skip
    result = freddie.run(cfg)
    loans = pd.read_parquet(root / "data/interim/loans.parquet").set_index("loan_seq_number")
    panel = pd.read_parquet(root / "data/interim/panel.parquet")
    return result, loans, panel


def _row(panel: pd.DataFrame, loan: str, month: str) -> pd.Series:
    rows = panel[(panel["loan_seq_number"] == loan) & (panel["t"] == T(month))]
    assert len(rows) == 1, f"{loan} {month} absent du panel"
    return rows.iloc[0]


def _y(panel: pd.DataFrame, loan: str, month: str) -> float:
    return _row(panel, loan, month)["y_pd12"]


def test_outcomes_and_event_months(prepared):
    _, loans, _ = prepared
    expected = {
        "A": ("default", "2009-09"), "B": ("prepaid", "2011-03"), "C": ("censored", "2009-06"),
        "D": ("active", None), "E": ("default", "2009-03"), "F": ("default", "2010-10"),
        "G": ("default", "2011-03"),
    }  # fmt: skip
    for loan, (outcome, month) in expected.items():
        assert loans.loc[loan, "outcome"] == outcome, loan
        event_t = loans.loc[loan, "event_t"]
        assert (math.isnan(event_t) if month is None else event_t == T(month)), loan


def test_panel_is_truncated_at_first_event(prepared):
    _, _, panel = prepared
    a = panel[panel["loan_seq_number"] == "A"]
    assert a["t"].max() == T("2009-09")
    assert a.loc[a["t"] == T("2009-09"), "is_event"].item() == 1
    assert a["is_event"].sum() == 1
    d = panel[panel["loan_seq_number"] == "D"]
    assert d["t"].max() == T("2015-12"), "les mois après la fin d'observation sont exclus"
    assert d["is_event"].sum() == 0


def test_missing_status_is_forward_filled_and_modification_persists(prepared):
    _, _, panel = prepared
    assert _row(panel, "D", "2013-05")["dpd_months"] == 0
    assert _row(panel, "D", "2013-12")["modified"] == 0
    assert _row(panel, "D", "2014-01")["modified"] == 1
    assert _row(panel, "D", "2015-06")["modified"] == 1


def test_ead_and_lgd(prepared):
    result, loans, _ = prepared
    assert loans.loc["A", "ead"] == 100_000
    assert loans.loc["A", "lgd"] == pytest.approx(0.5)  # perte lue après le défaut (cession 09)
    assert loans.loc["A", "lgd_imputed"] == 0
    # E : perte inconnue → médiane des LGD observées en apprentissage (A et F, G n'ont pas de perte).
    assert loans.loc["E", "ead"] == 90_000
    assert loans.loc["E", "lgd_imputed"] == 1
    assert loans.loc["E", "lgd"] == pytest.approx(result.stats["lgd_median_train"]) == pytest.approx(0.5)
    assert result.stats["lgd_median_source"] == "median_train"
    assert np.isnan(loans.loc["B", "lgd"]), "pas de LGD pour un prêt sans défaut"


def test_labels_never_use_information_beyond_the_window(prepared):
    _, _, panel = prepared
    assert _y(panel, "A", "2009-01") == 1          # défaut 8 mois plus tard, dans la fenêtre
    assert np.isnan(_y(panel, "A", "2009-09"))     # mois du défaut lui-même
    assert _y(panel, "F", "2010-03") == 1          # horizon au-delà de la fenêtre, mais défaut observé avant 2010-12
    assert np.isnan(_y(panel, "G", "2010-06"))     # défaut en 2011-03 : APRÈS la fin de l'apprentissage → inconnu
    assert np.isnan(_y(panel, "G", "2010-12"))
    assert _y(panel, "G", "2011-01") == 1          # même défaut, vu depuis la validation
    assert np.isnan(_y(panel, "B", "2010-06"))     # remboursé en 2011-03, hors fenêtre → inconnu
    assert _y(panel, "B", "2011-01") == 0          # horizon entièrement dans la validation, sans défaut
    assert np.isnan(_y(panel, "C", "2009-01"))     # censuré avant la fin de l'horizon
    assert _y(panel, "D", "2013-01") == 0
    assert np.isnan(_y(panel, "D", "2015-06"))     # horizon au-delà de la fin du test


def test_splits_follow_calendar(prepared):
    _, _, panel = prepared
    assert _row(panel, "B", "2010-12")["split"] == "train"
    assert _row(panel, "B", "2011-01")["split"] == "val"
    assert _row(panel, "D", "2013-01")["split"] == "test"


def test_missing_codes_become_nan_with_indicator(prepared):
    _, loans, _ = prepared
    assert np.isnan(loans.loc["B", "credit_score"]) and loans.loc["B", "is_missing_credit_score"] == 1
    assert loans.loc["A", "credit_score"] == 720 and loans.loc["A", "is_missing_credit_score"] == 0
    assert loans.loc["A", "district"] == 12


def test_statistics(prepared):
    result, _, _ = prepared
    stats = result.stats
    assert stats["n_loans"] == 7
    assert stats["outcomes"] == {"default": 4, "prepaid": 1, "censored": 1, "active": 1}
    assert set(stats["by_split"]) == {"train", "val", "test"}


def test_sampling_is_deterministic_and_capped():
    loans = pd.DataFrame({"loan_seq_number": [f"L{i}" for i in range(50)]})
    a = freddie.sample_loans(loans, 10, seed=0, year=2007)
    assert len(a) == 10
    assert a.equals(freddie.sample_loans(loans, 10, seed=0, year=2007))
    assert not a.equals(freddie.sample_loans(loans, 10, seed=0, year=2008))
    assert len(freddie.sample_loans(loans, 500, seed=0, year=2007)) == 50


def test_incoherent_windows_are_rejected():
    cfg = {"data": {"split": {"train_end": "2012-12", "val_end": "2011-12", "test_end": "2015-12"}}}
    with pytest.raises(ConfigError, match="incohérentes"):
        freddie.SplitBounds.from_config(cfg)


def test_missing_files_are_reported(tmp_path):
    cfg = {"seed": 0, "paths": {"root": str(tmp_path)}, "data": {
        "origination_years": [2005], "loans_per_year": 10, "observation_end": "2015-12",
        "default_dpd_months": 3, "label_horizon": 12, "lgd_fallback": 0.35,
        "split": {"train_end": "2010-12", "val_end": "2012-12", "test_end": "2015-12"}}}  # fmt: skip
    with pytest.raises(FileNotFoundError, match="sample_orig_2005.txt"):
        freddie.run(cfg)


def test_synthetic_cohorts_have_crisis_profile(tmp_path):
    """Sur les données synthétiques, la cohorte 2007 fait plus défaut que 2011."""
    from creditrl.data import synthetic

    synthetic.generate_freddie(tmp_path / "data/raw/freddie", [2007, 2011], 300, T("2015-12"), seed=0)
    cfg = {"seed": 0, "paths": {"root": str(tmp_path)}, "data": {
        "origination_years": [2007, 2011], "loans_per_year": 300, "observation_end": "2015-12",
        "default_dpd_months": 3, "label_horizon": 12, "lgd_fallback": 0.35,
        "split": {"train_end": "2010-12", "val_end": "2012-12", "test_end": "2015-12"}}}  # fmt: skip
    by_cohort = freddie.run(cfg).stats["outcomes_by_cohort"]
    assert by_cohort["2007"]["default"] > 2 * by_cohort["2011"].get("default", 0)
