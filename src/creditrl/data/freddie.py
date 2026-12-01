"""Phase 1 — Fichiers Freddie Mac → panel mensuel prêt × mois.

Étapes (chapitre 6, « Implémentation du pipeline de traitement des données ») :

1. Lecture des fichiers d'origination et de performance par POSITION de champ
   (``layout.py``), codes de valeurs manquantes → NaN + indicateur.
2. Tirage aléatoire de ``data.loans_per_year`` prêts par année d'origine.
3. Panel trié par prêt et par mois, statut de retard manquant propagé.
4. Issue de chaque prêt = PREMIER événement terminal :
   défaut (retard ≥ ``data.default_dpd_months`` mois, reprise « RA » ou sortie
   avec perte), remboursement (code 01) ou censure (rachat, cession).
   Le panel est tronqué au mois de cet événement (inclus).
5. EAD = dernier encours positif connu ; LGD = perte réalisée / EAD, bornée à
   [0, 1]. Perte inconnue → médiane des LGD des défauts de l'APPRENTISSAGE.
6. Découpage chronologique des lignes (apprentissage / validation / test) et
   étiquette ``y_pd12`` : défaut dans les ``data.label_horizon`` mois suivants,
   renseignée SEULEMENT si l'issue est observable avant la fin de la fenêtre
   de l'ensemble de la ligne (aucune information du futur).

Sorties (``<paths.interim>``) : ``loans.parquet`` (une ligne par prêt) et
``panel.parquet`` (une ligne par prêt et par mois).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from creditrl.data import layout
from creditrl.data.districts import STATE_TO_DISTRICT
from creditrl.pipeline import OK, StepResult
from creditrl.utils import config as config_utils
from creditrl.utils.fileio import atomic_path
from creditrl.utils.months import parse_month, to_iso
from creditrl.utils.paths import Paths
from creditrl.utils.seeding import make_rng

DEFAULT, PREPAID, CENSORED, ACTIVE = "default", "prepaid", "censored", "active"
SPLITS = ("train", "val", "test")

NUMERIC_ORIGINATION = (
    "credit_score", "mi_pct", "num_units", "cltv", "dti", "orig_upb",
    "ltv", "orig_rate", "orig_term", "num_borrowers",
)  # fmt: skip
CATEGORICAL_ORIGINATION = (
    "first_time_homebuyer", "occupancy", "channel", "property_type", "loan_purpose",
)  # fmt: skip
ORIGINATION_COLUMNS = (
    "loan_seq_number", "first_payment_date", "property_state",
    *NUMERIC_ORIGINATION, *CATEGORICAL_ORIGINATION,
)  # fmt: skip
PERFORMANCE_COLUMNS = (
    "loan_seq_number", "period", "current_upb", "delinquency_status", "loan_age",
    "remaining_months", "modification_flag", "zero_balance_code", "actual_loss",
)  # fmt: skip

PERFORMANCE_CHUNK_ROWS = 2_000_000


@dataclass(frozen=True)
class SplitBounds:
    """Derniers mois (indices continus) des trois fenêtres chronologiques."""

    train_end: int
    val_end: int
    test_end: int

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> SplitBounds:
        bounds = cls(
            train_end=parse_month(config_utils.get(cfg, "data.split.train_end")),
            val_end=parse_month(config_utils.get(cfg, "data.split.val_end")),
            test_end=parse_month(config_utils.get(cfg, "data.split.test_end")),
        )
        if not bounds.train_end < bounds.val_end < bounds.test_end:
            raise config_utils.ConfigError("Fenêtres incohérentes : il faut train_end < val_end < test_end.")
        return bounds

    def assign(self, t: pd.Series) -> pd.Series:
        """Ensemble de chaque mois ; chaîne vide au-delà de test_end."""
        split = np.select(
            [t <= self.train_end, t <= self.val_end, t <= self.test_end], list(SPLITS), default=""
        )
        return pd.Series(split, index=t.index)

    def window_end(self, split: pd.Series) -> pd.Series:
        ends = {"train": self.train_end, "val": self.val_end, "test": self.test_end}
        return split.map(ends).astype(float)


# --------------------------------------------------------------------------- #
#  Lecture
# --------------------------------------------------------------------------- #
def yyyymm_to_t(values: pd.Series) -> pd.Series:
    """AAAAMM (texte ou entier) → indice mensuel continu ; NaN si illisible."""
    v = pd.to_numeric(values, errors="coerce")
    month = v % 100
    t = (v // 100) * 12 + month - 1
    return t.where(month.between(1, 12))


# Lecture par position de champ, en texte, sans interpréter les valeurs
# (les codes de valeurs manquantes sont traités ensuite, explicitement).
_CSV_OPTIONS: dict[str, Any] = {
    "sep": layout.SEPARATOR, "header": None, "dtype": str,
    "keep_default_na": False, "na_filter": False, "engine": "c",
}  # fmt: skip


def _usecols(fields: dict[str, int], columns: tuple[str, ...]) -> tuple[list[int], dict[int, str]]:
    return sorted(fields[name] for name in columns), {fields[name]: name for name in columns}


def _clean_names(df: pd.DataFrame, names: dict[int, str]) -> pd.DataFrame:
    df = df.rename(columns=names)
    return df.apply(lambda col: col.str.strip())


def _read_fields(path: Path, fields: dict[str, int], columns: tuple[str, ...]) -> pd.DataFrame:
    positions, names = _usecols(fields, columns)
    return _clean_names(pd.read_csv(path, usecols=positions, **_CSV_OPTIONS), names)


def _read_fields_by_chunks(
    path: Path, fields: dict[str, int], columns: tuple[str, ...], chunksize: int
) -> Iterator[pd.DataFrame]:
    positions, names = _usecols(fields, columns)
    with pd.read_csv(path, usecols=positions, chunksize=chunksize, **_CSV_OPTIONS) as reader:
        for chunk in reader:
            yield _clean_names(chunk, names)


def read_origination(path: Path) -> pd.DataFrame:
    return _read_fields(path, layout.ORIGINATION_FIELDS, ORIGINATION_COLUMNS)


def read_performance(path: Path, loan_ids: set[str] | None = None) -> pd.DataFrame:
    """Lit le fichier mensuel par blocs, en ne gardant que les prêts demandés."""
    parts = []
    for chunk in _read_fields_by_chunks(path, layout.PERFORMANCE_FIELDS, PERFORMANCE_COLUMNS, PERFORMANCE_CHUNK_ROWS):
        if loan_ids is not None:
            chunk = chunk[chunk["loan_seq_number"].isin(loan_ids)]
        parts.append(chunk)
    if not parts:
        return pd.DataFrame(columns=list(PERFORMANCE_COLUMNS))
    return pd.concat(parts, ignore_index=True)


def clean_origination(raw: pd.DataFrame, orig_year: int) -> pd.DataFrame:
    """Types, codes de valeurs manquantes → NaN + ``is_missing_<var>``, district."""
    df = pd.DataFrame({"loan_seq_number": raw["loan_seq_number"]})
    df["orig_year"] = orig_year
    for col in (*NUMERIC_ORIGINATION, *CATEGORICAL_ORIGINATION):
        values = raw[col]
        missing = values.eq("") | values.isin(layout.MISSING_CODES.get(col, set()))
        if col in NUMERIC_ORIGINATION:
            df[col] = pd.to_numeric(values.where(~missing), errors="coerce")
        else:
            df[col] = values.where(~missing)
        if col in layout.MISSING_CODES:
            df[f"is_missing_{col}"] = df[col].isna().astype("int8")
    state = raw["property_state"].str.upper()
    df["property_state"] = state.mask(state.eq(""))  # vide → manquant
    df["district"] = df["property_state"].map(STATE_TO_DISTRICT).astype("Int8")
    df["first_payment_t"] = yyyymm_to_t(raw["first_payment_date"]).astype("Int32")
    return df


def sample_loans(loans: pd.DataFrame, n: int, seed: int, year: int) -> pd.DataFrame:
    """Tirage sans remise de ``n`` prêts (tous si le fichier en contient moins)."""
    if len(loans) <= n:
        return loans.reset_index(drop=True)
    rng = make_rng(seed, "prepare-sample", year)
    index = np.sort(rng.choice(len(loans), size=n, replace=False))
    return loans.iloc[index].reset_index(drop=True)


# --------------------------------------------------------------------------- #
#  Panel, issues, EAD
# --------------------------------------------------------------------------- #
def build_panel(perf: pd.DataFrame, default_dpd_months: int, observation_end: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construit le panel tronqué au premier événement et le tableau des issues par prêt."""
    p = pd.DataFrame({"loan_seq_number": perf["loan_seq_number"], "t": yyyymm_to_t(perf["period"])})
    p["current_upb"] = pd.to_numeric(perf["current_upb"], errors="coerce")
    p["loan_age"] = pd.to_numeric(perf["loan_age"], errors="coerce")
    p["remaining_months"] = pd.to_numeric(perf["remaining_months"], errors="coerce")
    p["actual_loss"] = pd.to_numeric(perf["actual_loss"], errors="coerce")
    status = perf["delinquency_status"]
    zb = perf["zero_balance_code"]
    p["zero_balance_code"] = zb.where(zb.eq(""), zb.str.zfill(2))
    p["is_reo"] = status.eq(layout.DELINQUENCY_REO)
    p["_dpd_raw"] = pd.to_numeric(status.where(~p["is_reo"]), errors="coerce")
    p["_modified_raw"] = perf["modification_flag"].isin(["Y", "P"])

    p = p[p["t"].notna() & (p["t"] <= observation_end)]
    p = (
        p.sort_values(["loan_seq_number", "t"], kind="stable")
        .drop_duplicates(["loan_seq_number", "t"], keep="last")
        .reset_index(drop=True)
    )
    p["t"] = p["t"].astype("int32")
    loan = p["loan_seq_number"]

    # Statut manquant : on propage le dernier statut connu ; en tout début de
    # vie, sans statut antérieur, le prêt est supposé à jour.
    dpd = p["_dpd_raw"].groupby(loan).ffill()
    n_status_filled = int((p["_dpd_raw"].isna() & ~p["is_reo"]).sum())
    p["dpd_months"] = dpd.fillna(0).astype("int16")
    p["modified"] = p["_modified_raw"].groupby(loan).cummax().astype("int8")

    default_row = (p["dpd_months"] >= default_dpd_months) | p["is_reo"] | p["zero_balance_code"].isin(layout.DEFAULT_LOSS_CODES)
    event = np.select(
        [default_row, p["zero_balance_code"].isin(layout.PREPAYMENT_CODES), p["zero_balance_code"].isin(layout.CENSORING_CODES)],
        [DEFAULT, PREPAID, CENSORED],
        default="",
    )
    first_event = (
        p.loc[event != "", ["loan_seq_number", "t"]]
        .assign(outcome=event[event != ""])
        .groupby("loan_seq_number", sort=False)
        .first()
        .rename(columns={"t": "event_t"})
    )

    # Perte réalisée : lue sur TOUT l'historique, car la cession du bien
    # (code 02/03/09) survient souvent plusieurs mois après le défaut.
    loss_rows = p[p["zero_balance_code"].isin(layout.DEFAULT_LOSS_CODES) & p["actual_loss"].notna()]
    realized_loss = loss_rows.groupby("loan_seq_number")["actual_loss"].first()

    events = pd.DataFrame(index=pd.Index(loan.unique(), name="loan_seq_number"))
    events = events.join(first_event)
    events["outcome"] = events["outcome"].fillna(ACTIVE)
    events["realized_loss"] = realized_loss

    # Troncature au premier événement (mois de l'événement inclus).
    p = p.join(events["event_t"], on="loan_seq_number")
    p = p[p["event_t"].isna() | (p["t"] <= p["event_t"])].reset_index(drop=True)
    p["is_event"] = (p["t"] == p["event_t"]).astype("int8")

    # EAD : dernier encours positif connu jusqu'à l'événement.
    events["ead"] = p[p["current_upb"] > 0].groupby("loan_seq_number")["current_upb"].last()
    events["last_t"] = p.groupby("loan_seq_number")["t"].max()
    events.attrs["n_status_filled"] = n_status_filled

    panel = p.drop(columns=["_dpd_raw", "_modified_raw", "actual_loss", "event_t"])
    return panel, events


def compute_lgd(events: pd.DataFrame, train_end: int, fallback: float) -> tuple[pd.DataFrame, dict[str, Any]]:
    """LGD observée bornée à [0, 1] ; imputation par la médiane des défauts d'apprentissage.

    Convention Freddie Mac (à vérifier dans le guide) : une perte est NÉGATIVE
    dans ``actual_loss``. Un gain (valeur positive) donne une LGD nulle.
    """
    events = events.copy()
    is_default = events["outcome"].eq(DEFAULT)
    observed = (-events["realized_loss"] / events["ead"]).clip(0.0, 1.0)
    observed = observed.where(is_default & events["ead"].gt(0))

    train_lgd = observed[is_default & (events["event_t"] <= train_end)].dropna()
    if len(train_lgd):
        median, source = float(train_lgd.median()), "median_train"
    else:
        median, source = float(fallback), "fallback"

    events["lgd_imputed"] = (is_default & observed.isna()).astype("int8")
    events["lgd"] = observed.where(~is_default | observed.notna(), median).where(is_default)
    info = {
        "lgd_median_train": median,
        "lgd_median_source": source,
        "n_lgd_observed_train": int(len(train_lgd)),
        "share_lgd_imputed": float(events.loc[is_default, "lgd_imputed"].mean()) if is_default.any() else None,
    }
    return events, info


# --------------------------------------------------------------------------- #
#  Étiquette de défaut à horizon fixe
# --------------------------------------------------------------------------- #
def label_default_horizon(panel: pd.DataFrame, events: pd.DataFrame, horizon: int, bounds: SplitBounds) -> pd.Series:
    """``y`` = 1 si défaut dans ]t, t + horizon], 0 sinon, NaN si non observable.

    Observable = l'issue est connue AVANT la fin de la fenêtre de l'ensemble de
    la ligne (``window_end``) :
    - défaut dans l'horizon et au plus tard à ``window_end`` → 1 ;
    - horizon entièrement dans la fenêtre, sans défaut ni censure avant
      ``t + horizon`` → 0 ;
    - horizon qui dépasse la fenêtre : 0 seulement si le prêt a été remboursé
      dans la fenêtre et avant ``t + horizon`` (aucun défaut possible) ;
    - le mois de l'événement terminal lui-même → NaN.
    """
    info = events[["outcome", "event_t"]].reindex(panel["loan_seq_number"]).reset_index(drop=True)
    t = panel["t"].astype(float).reset_index(drop=True)
    window_end = bounds.window_end(panel["split"].reset_index(drop=True))
    outcome, event_t = info["outcome"], info["event_t"]
    is_event = panel["is_event"].reset_index(drop=True).astype(bool)
    horizon_end = t + float(horizon)

    default_in_h = outcome.eq(DEFAULT) & (event_t > t) & (event_t <= horizon_end)
    censored_before = outcome.eq(CENSORED) & (event_t <= horizon_end)
    prepaid_known = outcome.eq(PREPAID) & (event_t <= window_end) & (event_t <= horizon_end)
    full_window = horizon_end <= window_end

    y = pd.Series(np.nan, index=t.index)
    y[default_in_h & (event_t <= window_end)] = 1.0
    rest = ~default_in_h & ~is_event
    y[rest & full_window & ~censored_before] = 0.0
    y[rest & ~full_window & prepaid_known] = 0.0
    y[is_event] = np.nan
    y.index = panel.index
    return y


# --------------------------------------------------------------------------- #
#  Étape du pipeline
# --------------------------------------------------------------------------- #
def _year_files(raw_dir: Path, years: list[int]) -> list[tuple[int, Path, Path]]:
    files, missing = [], []
    for year in years:
        orig = raw_dir / layout.origination_filename(year)
        perf = raw_dir / layout.performance_filename(year)
        missing += [str(p) for p in (orig, perf) if not p.is_file()]
        files.append((year, orig, perf))
    if missing:
        raise FileNotFoundError(
            "Fichiers Freddie Mac manquants (à télécharger puis décompresser) :\n  " + "\n  ".join(missing)
        )
    return files


def run(cfg: dict[str, Any], **_: Any) -> StepResult:
    """Étape ``creditrl prepare``."""
    get = config_utils.get
    paths = Paths.from_config(cfg)
    seed = int(get(cfg, "seed"))
    years = [int(y) for y in get(cfg, "data.origination_years")]
    loans_per_year = int(get(cfg, "data.loans_per_year"))
    default_dpd = int(get(cfg, "data.default_dpd_months"))
    horizon = int(get(cfg, "data.label_horizon"))
    observation_end = parse_month(get(cfg, "data.observation_end"))
    bounds = SplitBounds.from_config(cfg)

    loans_parts, perf_parts = [], []
    for year, orig_path, perf_path in _year_files(paths.raw / layout.RAW_DIRNAME, years):
        loans_year = sample_loans(clean_origination(read_origination(orig_path), year), loans_per_year, seed, year)
        loans_parts.append(loans_year)
        perf_parts.append(read_performance(perf_path, set(loans_year["loan_seq_number"])))
    loans = pd.concat(loans_parts, ignore_index=True)
    perf = pd.concat(perf_parts, ignore_index=True)
    del perf_parts

    panel, events = build_panel(perf, default_dpd, observation_end)
    del perf
    events, lgd_info = compute_lgd(events, bounds.train_end, float(get(cfg, "data.lgd_fallback")))

    panel["split"] = bounds.assign(panel["t"])
    panel = panel[panel["split"] != ""].reset_index(drop=True)
    panel["y_pd12"] = label_default_horizon(panel, events, horizon, bounds)

    n_without_history = int((~loans["loan_seq_number"].isin(events.index)).sum())
    loans = loans.merge(events.reset_index(), on="loan_seq_number", how="inner")

    out_dir = paths.interim
    out_dir.mkdir(parents=True, exist_ok=True)
    loans_path, panel_path = out_dir / "loans.parquet", out_dir / "panel.parquet"
    with atomic_path(loans_path) as tmp:
        loans.to_parquet(tmp, index=False)
    with atomic_path(panel_path) as tmp:
        panel.to_parquet(tmp, index=False)

    stats = _statistics(loans, panel, bounds)
    stats.update(lgd_info)
    stats["n_loans_without_performance"] = n_without_history
    stats["n_status_filled"] = events.attrs.get("n_status_filled", 0)
    default_rate = stats["outcomes_share"].get(DEFAULT, 0.0)
    return StepResult(
        OK,
        outputs=[loans_path, panel_path],
        stats=stats,
        message=f"{len(loans)} prêts, {len(panel)} lignes, taux de défaut {default_rate:.1%}",
    )


def _statistics(loans: pd.DataFrame, panel: pd.DataFrame, bounds: SplitBounds) -> dict[str, Any]:
    """Statistiques reportées dans le manifeste, puis dans le tableau 7.x du mémoire."""
    by_cohort = (
        loans.groupby("orig_year")["outcome"]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
        .round(4)
    )
    by_split = {}
    for split in SPLITS:
        rows = panel[panel["split"] == split]
        labelled = rows["y_pd12"].dropna()
        by_split[split] = {
            "rows": int(len(rows)),
            "loans": int(rows["loan_seq_number"].nunique()),
            "labelled_rows": int(len(labelled)),
            "label_positive_rate": round(float(labelled.mean()), 4) if len(labelled) else None,
        }
    return {
        "n_loans": int(len(loans)),
        "n_rows": int(len(panel)),
        "period": [to_iso(int(panel["t"].min())), to_iso(int(panel["t"].max()))] if len(panel) else None,
        "windows": {
            "train_end": to_iso(bounds.train_end),
            "val_end": to_iso(bounds.val_end),
            "test_end": to_iso(bounds.test_end),
        },
        "outcomes": loans["outcome"].value_counts().to_dict(),
        "outcomes_share": loans["outcome"].value_counts(normalize=True).round(4).to_dict(),
        "outcomes_by_cohort": {str(k): v for k, v in by_cohort.to_dict(orient="index").items()},
        "by_split": by_split,
        "missing_share": {
            col.removeprefix("is_missing_"): round(float(loans[col].mean()), 4)
            for col in loans.columns
            if col.startswith("is_missing_")
        },
        "district_unknown": int(loans["district"].isna().sum()),
    }
