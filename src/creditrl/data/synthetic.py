"""Données synthétiques au format exact de Freddie Mac et du Beige Book.

But : faire tourner tout le pipeline de bout en bout en quelques minutes
(configuration `smoke`) pour tester la plomberie avant de dépenser des heures
de GPU. AUCUN résultat du mémoire ne doit provenir de ces données.

Le générateur n'est pas un modèle économique réaliste, mais il reproduit les
propriétés dont le pipeline a besoin :
- fichiers sans en-tête, séparateur « | », codes de valeurs manquantes ;
- trajectoires mensuelles avec retards, guérisons, modifications ;
- les trois issues : défaut (reprise « RA » puis code 09, ou vente à perte 03),
  remboursement (01), censure (06) et fin des données ;
- un choc macroéconomique 2007-2010, plus fort dans certains districts, qui
  pilote à la fois les défauts ET le ton des rapports Beige Book. Les textes
  contiennent donc un vrai signal, ce qui permet de vérifier que la chaîne
  texte -> variables -> agent transmet bien l'information.
"""

from __future__ import annotations

import math
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from creditrl.data import layout
from creditrl.data.beigebook_files import MANUAL_DIRNAME, manual_filename
from creditrl.data.districts import DISTRICT_NAMES, STATE_TO_DISTRICT
from creditrl.pipeline import OK, StepResult
from creditrl.utils import config as config_utils
from creditrl.utils.config import ConfigError
from creditrl.utils.months import from_index, month_index, parse_month, to_yyyymm
from creditrl.utils.paths import Paths
from creditrl.utils.seeding import make_rng

FREDDIE_DIRNAME = layout.RAW_DIRNAME

# --------------------------------------------------------------------------- #
# Environnement macroéconomique synthétique
# --------------------------------------------------------------------------- #
# Taux de marché indicatifs (incitation au refinancement).
MARKET_RATE = {
    2003: 5.8, 2004: 5.8, 2005: 5.9, 2006: 6.4, 2007: 6.3, 2008: 6.0, 2009: 5.0,
    2010: 4.7, 2011: 4.5, 2012: 3.7, 2013: 4.0, 2014: 4.2, 2015: 3.9, 2016: 3.7,
}
# Districts les plus touchés par la crise immobilière (Atlanta, San Francisco...).
DISTRICT_AMPLIFICATION = {6: 1.35, 12: 1.45, 7: 1.15, 4: 1.05}

# Poids de tirage des États (grossièrement proportionnels au volume de prêts).
_MAINLAND = [s for s in STATE_TO_DISTRICT if s not in {"PR", "VI", "GU"}]
_HEAVY = {"CA": 12, "FL": 7, "TX": 7, "NY": 5, "IL": 4, "PA": 4, "OH": 3, "GA": 3,
          "MI": 3, "NC": 3, "NJ": 3, "VA": 3, "WA": 2, "AZ": 2, "MA": 2, "CO": 2,
          "MN": 2, "MO": 2, "TN": 2, "NV": 1.5}
STATES = np.array(_MAINLAND)
STATE_PROBS = np.array([_HEAVY.get(s, 0.5) for s in _MAINLAND], dtype=float)
STATE_PROBS /= STATE_PROBS.sum()

# Dates de publication du Beige Book (8 par an), approximatives.
BEIGEBOOK_DATES = [(1, 15), (3, 5), (4, 16), (6, 1), (7, 15), (9, 3), (10, 15), (11, 30)]

# Paramètres de la dynamique de crédit.
P_CENSOR = 0.0004          # rachat / cession de portefeuille, par mois
P_TERMINATE_DEEP = 0.22    # sortie du portefeuille par mois une fois >= 6 mois de retard
P_SHORT_SALE = 0.30        # part des sorties en vente à perte (sinon reprise RA puis 09)


def macro_stress(t: int, district: int) -> float:
    """Intensité du choc macroéconomique (0 à 1) au mois t dans un district."""
    year_frac = t / 12
    base = math.exp(-(((year_frac - 2009.3) / 1.4) ** 2))
    return min(1.0, base * DISTRICT_AMPLIFICATION.get(district, 1.0))


def _market_rate(t: int) -> float:
    year, _ = from_index(t)
    return MARKET_RATE.get(year, 4.5)


# --------------------------------------------------------------------------- #
# Freddie Mac
# --------------------------------------------------------------------------- #
def _row(layout_map: dict[str, int], values: dict[str, Any]) -> str:
    fields = [""] * layout.n_fields(layout_map)
    for name, value in values.items():
        fields[layout_map[name]] = "" if value is None else str(value)
    return layout.SEPARATOR.join(fields)


def _make_loan(rng: np.random.Generator, year: int, idx: int) -> dict[str, Any]:
    orig_month = int(rng.integers(1, 13))
    first_payment_t = month_index(year, orig_month) + 2
    term = 180 if rng.random() < 0.1 else 360
    state = str(rng.choice(STATES, p=STATE_PROBS))
    credit_score = int(np.clip(rng.normal(725, 50), 450, 850))
    dti = int(np.clip(rng.normal(34, 9), 5, 60))
    ltv = int(np.clip(rng.normal(75, 12), 20, 97))
    vintage = {2005: 0.3, 2006: 0.6, 2007: 0.6, 2008: 0.2}.get(year, 0.0)
    rate = round(MARKET_RATE.get(year, 4.5) + rng.normal(0, 0.35), 3)
    upb = int(rng.uniform(60, 450)) * 1000
    risk_z = (-0.012 * (credit_score - 725) + 0.03 * (ltv - 75) + 0.02 * (dti - 34) + vintage)
    quarter = (orig_month - 1) // 3 + 1
    return {
        "loan_seq_number": f"F{year % 100:02d}Q{quarter}{idx:07d}",
        "credit_score": credit_score,
        "dti": dti,
        "ltv": ltv,
        "cltv": min(ltv + int(rng.integers(0, 6)), 120),
        "rate": rate,
        "upb": upb,
        "term": term,
        "state": state,
        "district": STATE_TO_DISTRICT[state],
        "first_payment_t": first_payment_t,
        "risk_z": risk_z,
        "orig_month": orig_month,
        "year": year,
    }


def _origination_line(rng: np.random.Generator, loan: dict[str, Any]) -> str:
    credit_score = "9999" if rng.random() < 0.01 else loan["credit_score"]
    dti = "999" if rng.random() < 0.02 else loan["dti"]
    values = {
        "credit_score": credit_score,
        "first_payment_date": to_yyyymm(loan["first_payment_t"]),
        "first_time_homebuyer": "Y" if rng.random() < 0.15 else "N",
        "maturity_date": to_yyyymm(loan["first_payment_t"] + loan["term"] - 1),
        "msa": "" if rng.random() < 0.1 else int(rng.integers(10000, 49999)),
        "mi_pct": 25 if loan["ltv"] > 80 else 0,
        "num_units": 1,
        "occupancy": str(rng.choice(["P", "I", "S"], p=[0.9, 0.07, 0.03])),
        "cltv": loan["cltv"],
        "dti": dti,
        "orig_upb": loan["upb"],
        "ltv": loan["ltv"],
        "orig_rate": f"{loan['rate']:.3f}",
        "channel": str(rng.choice(["R", "B", "C"], p=[0.6, 0.2, 0.2])),
        "ppm_flag": "N",
        "amortization_type": "FRM",
        "property_state": loan["state"],
        "property_type": str(rng.choice(["SF", "PU", "CO"], p=[0.7, 0.2, 0.1])),
        "postal_code": f"{int(rng.integers(100, 999))}00",
        "loan_seq_number": loan["loan_seq_number"],
        "loan_purpose": str(rng.choice(["P", "C", "N"], p=[0.5, 0.25, 0.25])),
        "orig_term": loan["term"],
        "num_borrowers": int(rng.choice([1, 2], p=[0.45, 0.55])),
        "seller_name": "Other sellers",
        "servicer_name": "Other servicers",
    }
    return _row(layout.ORIGINATION_FIELDS, values)


def _loss_fields(rng: np.random.Generator, balance: float, stress: float) -> dict[str, Any]:
    lgd = float(np.clip(rng.beta(2.0, 3.5) * (1 + 0.5 * stress), 0.02, 0.95))
    expenses = round(balance * rng.uniform(0.03, 0.08), 2)
    loss = round(balance * lgd, 2)
    return {
        "net_sales_proceeds": round(balance - loss + expenses, 2),
        "expenses": -expenses,
        "actual_loss": -loss,   # convention : perte négative
    }


def _simulate_loan(rng: np.random.Generator, loan: dict[str, Any], end_t: int) -> tuple[list[str], str]:
    """Simule la trajectoire mensuelle d'un prêt. Renvoie (lignes, issue)."""
    lines: list[str] = []
    monthly_rate = loan["rate"] / 1200
    term = loan["term"]
    payment = loan["upb"] * monthly_rate / (1 - (1 + monthly_rate) ** -term)
    balance = float(loan["upb"])
    status = 0
    modified = False
    district = loan["district"]

    def emit(t: int, k: int, **extra: Any) -> None:
        values = {
            "loan_seq_number": loan["loan_seq_number"],
            "period": to_yyyymm(t),
            "current_upb": f"{balance:.2f}",
            "delinquency_status": str(status),
            "loan_age": k,
            "remaining_months": term - k,
            "modification_flag": "Y" if modified else "",
            "current_rate": f"{loan['rate']:.3f}",
        }
        values.update(extra)
        lines.append(_row(layout.PERFORMANCE_FIELDS, values))

    for k in range(term):
        t = loan["first_payment_t"] + k
        if t > end_t:
            return lines, "end_of_data"
        stress = macro_stress(t, district)

        if rng.random() < P_CENSOR:
            emit(t, k, current_upb="0.00", zero_balance_code="06", zero_balance_date=to_yyyymm(t))
            return lines, "censored"

        if status == 0:
            incentive = max(0.0, loan["rate"] - _market_rate(t))
            p_prepay = min(0.05, (0.004 + 0.015 * incentive) * (1 - 0.6 * stress))
            if rng.random() < p_prepay:
                balance = 0.0
                emit(t, k, zero_balance_code="01", zero_balance_date=to_yyyymm(t))
                return lines, "prepaid"
            p_delinquent = min(0.15, 0.0025 * math.exp(loan["risk_z"]) * (1 + 5 * stress))
            if rng.random() < p_delinquent:
                status = 1
        elif status <= 2:
            p_cure = 0.40 * (1 - 0.5 * stress)
            u = rng.random()
            if u < p_cure:
                status = 0
            elif u < p_cure + 0.45:
                status += 1
        else:
            if rng.random() < 0.08:
                status = 0
                modified = modified or rng.random() < 0.4
            else:
                status = min(status + 1, 36)

        if status == 0:
            balance = max(0.0, balance * (1 + monthly_rate) - payment)

        if status >= 6 and rng.random() < P_TERMINATE_DEEP:
            losses = _loss_fields(rng, balance, stress)
            if rng.random() < P_SHORT_SALE:
                balance = 0.0
                emit(t, k, zero_balance_code="03", zero_balance_date=to_yyyymm(t), **losses)
                return lines, "default_loss"
            # Reprise du bien (RA), puis cession du bien saisi le mois suivant (09).
            status_label = layout.DELINQUENCY_REO
            lines.append(_row(layout.PERFORMANCE_FIELDS, {
                "loan_seq_number": loan["loan_seq_number"], "period": to_yyyymm(t),
                "current_upb": f"{balance:.2f}", "delinquency_status": status_label,
                "loan_age": k, "remaining_months": term - k,
                "modification_flag": "Y" if modified else "", "current_rate": f"{loan['rate']:.3f}",
            }))
            if t + 1 > end_t:
                return lines, "end_of_data"
            lines.append(_row(layout.PERFORMANCE_FIELDS, {
                "loan_seq_number": loan["loan_seq_number"], "period": to_yyyymm(t + 1),
                "current_upb": "0.00", "delinquency_status": status_label,
                "loan_age": k + 1, "remaining_months": term - k - 1,
                "modification_flag": "Y" if modified else "", "current_rate": f"{loan['rate']:.3f}",
                "zero_balance_code": "09", "zero_balance_date": to_yyyymm(t + 1), **losses,
            }))
            return lines, "default_loss"

        emit(t, k)

    return lines, "matured"


def generate_freddie(
    out_dir: Path, years: list[int], loans_per_year: int, end_t: int, seed: int
) -> tuple[list[Path], dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    outcomes: Counter[str] = Counter()
    n_rows = 0
    for year in years:
        rng = make_rng(seed, "synthetic-freddie", year)
        orig_lines, perf_lines = [], []
        for idx in range(loans_per_year):
            loan = _make_loan(rng, year, idx)
            orig_lines.append(_origination_line(rng, loan))
            lines, outcome = _simulate_loan(rng, loan, end_t)
            perf_lines.extend(lines)
            outcomes[outcome] += 1
        orig_path = out_dir / layout.origination_filename(year)
        perf_path = out_dir / layout.performance_filename(year)
        orig_path.write_text("\n".join(orig_lines) + "\n", encoding="utf-8")
        perf_path.write_text("\n".join(perf_lines) + "\n", encoding="utf-8")
        files += [orig_path, perf_path]
        n_rows += len(perf_lines)
    stats = {
        "n_loans": loans_per_year * len(years),
        "n_performance_rows": n_rows,
        "outcomes": dict(sorted(outcomes.items())),
    }
    return files, stats


# --------------------------------------------------------------------------- #
# Beige Book
# --------------------------------------------------------------------------- #
SECTORS: dict[str, dict[str, list[str]]] = {
    "Real Estate and Construction": {
        "positive": [
            "Home sales rose at a solid pace and contacts reported rising prices in most markets.",
            "Residential construction expanded and builders were optimistic about the coming months.",
        ],
        "neutral": [
            "Home sales were little changed and prices were generally stable.",
            "Residential construction activity held steady at modest levels.",
        ],
        "negative": [
            "Home sales declined sharply and prices continued to fall across the District.",
            "Contacts reported a rising number of foreclosures and a large inventory of unsold homes.",
        ],
    },
    "Employment and Wages": {
        "positive": [
            "Employers added workers at a steady pace and labor markets remained tight.",
            "Hiring increased in several sectors and wage pressures edged up.",
        ],
        "neutral": [
            "Employment levels were mostly flat and wage growth remained modest.",
            "Contacts described hiring as cautious but stable.",
        ],
        "negative": [
            "Layoffs increased and many employers announced hiring freezes.",
            "Unemployment rose and contacts expected further job cuts.",
        ],
    },
    "Consumer Spending": {
        "positive": [
            "Retail sales grew briskly and auto dealers reported strong demand.",
            "Consumer spending increased and tourism activity was robust.",
        ],
        "neutral": [
            "Retail sales were mixed, with modest gains in some categories.",
            "Consumer spending was largely unchanged from the previous report.",
        ],
        "negative": [
            "Retail sales weakened as consumers cut back on discretionary purchases.",
            "Auto sales fell significantly and retailers reported declining traffic.",
        ],
    },
    "Banking and Finance": {
        "positive": [
            "Loan demand strengthened and credit quality remained good.",
            "Bankers reported healthy loan growth and low delinquency rates.",
        ],
        "neutral": [
            "Loan demand was steady and credit standards were largely unchanged.",
            "Bankers described credit conditions as stable.",
        ],
        "negative": [
            "Bankers reported rising delinquencies on residential mortgages and tightened lending standards.",
            "Credit quality deteriorated and loan demand weakened further.",
        ],
    },
    "Manufacturing": {
        "positive": [
            "Manufacturing activity expanded and new orders increased.",
            "Factories reported higher production and improving shipments.",
        ],
        "neutral": [
            "Manufacturing activity was flat on balance.",
            "Factory output was little changed and orders were steady.",
        ],
        "negative": [
            "Manufacturers reported falling orders and reduced production schedules.",
            "Several plants cut shifts in response to weak demand.",
        ],
    },
}


def _tone(score: float) -> str:
    if score > 0.55:
        return "negative"
    if score > 0.25:
        return "neutral"
    return "positive"


def _beigebook_text(rng: np.random.Generator, district: int, t: int) -> tuple[str, Counter[str]]:
    stress = macro_stress(t, district)
    lines = [f"Federal Reserve Bank of {DISTRICT_NAMES[district]}", "", "Summary of Economic Activity", ""]
    tones: Counter[str] = Counter()
    for sector, by_tone in SECTORS.items():
        tone = _tone(stress + rng.normal(0, 0.15))
        tones[tone] += 1
        sentences = list(by_tone[tone])
        rng.shuffle(sentences)
        lines += [sector, " ".join(sentences), ""]
    return "\n".join(lines).rstrip() + "\n", tones


def generate_beigebook(
    out_dir: Path, first_year: int, last_year: int, seed: int
) -> tuple[list[Path], dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    tones: Counter[str] = Counter()
    for year in range(first_year, last_year + 1):
        for month, day in BEIGEBOOK_DATES:
            pub = date(year, month, day)
            for district in DISTRICT_NAMES:
                rng = make_rng(seed, "synthetic-beigebook", pub.isoformat(), district)
                text, doc_tones = _beigebook_text(rng, district, month_index(year, month))
                path = out_dir / manual_filename(pub, district)
                path.write_text(text, encoding="utf-8")
                files.append(path)
                tones.update(doc_tones)
    stats = {"n_documents": len(files), "sector_tones": dict(sorted(tones.items()))}
    return files, stats


# --------------------------------------------------------------------------- #
# Étape du pipeline
# --------------------------------------------------------------------------- #
def run(cfg: dict[str, Any], **_: Any) -> StepResult:
    """Étape ``creditrl synth`` : écrit les fichiers bruts synthétiques dans ``paths.raw``."""
    if not config_utils.get(cfg, "data.synthetic", False):
        raise ConfigError(
            "Refus de générer des données synthétiques avec une configuration où "
            "data.synthetic est faux : elles risqueraient de se mélanger aux données réelles. "
            "Utilisez configs/smoke.yaml."
        )
    raw = Paths.from_config(cfg).raw
    seed = int(config_utils.get(cfg, "seed"))
    freddie_files, freddie_stats = generate_freddie(
        raw / FREDDIE_DIRNAME,
        years=[int(y) for y in config_utils.get(cfg, "data.origination_years")],
        loans_per_year=int(config_utils.get(cfg, "data.loans_per_year")),
        end_t=parse_month(config_utils.get(cfg, "data.observation_end")),
        seed=seed,
    )
    first_year, last_year = config_utils.get(cfg, "text.beigebook_years")
    _bb_files, bb_stats = generate_beigebook(raw / MANUAL_DIRNAME, int(first_year), int(last_year), seed)
    return StepResult(
        OK,
        outputs=freddie_files,  # les ~1 000 fichiers Beige Book sont résumés dans les stats
        stats={"freddie": freddie_stats, "beigebook": bb_stats},
        message=(
            f"{freddie_stats['n_loans']} prêts, {freddie_stats['n_performance_rows']} lignes "
            f"mensuelles, {bb_stats['n_documents']} rapports Beige Book"
        ),
    )
