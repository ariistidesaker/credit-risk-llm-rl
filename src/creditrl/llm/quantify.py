"""Quantification des signaux et alignement temporel (chapitre 4, section quantification).

Par document et par catégorie (6 catégories) :
- ``q_<cat>_unfav`` / ``q_<cat>_fav`` : DENSITÉ de signaux défavorables /
  favorables (nombre rapporté au nombre de segments du document, pour
  comparer des rapports de longueurs différentes) ;
- ``q_<cat>_v`` : moyenne de l'orientation v = polarité × intensité
  (∈ [-3, 3]) pondérée par la pertinence, sur les signaux de polarité
  déterminée (0 sans signal) ;
- ``q_<cat>_present`` : présence d'au moins un signal de la catégorie.

Variables de document :
- ``q_share_indeterminate`` : part des signaux de polarité indéterminée ;
- ``q_no_signal`` : document analysé mais sans aucun signal ;
- ``q_share_failed`` : part des segments en échec d'extraction.

Ces quatre situations restent distinctes, comme l'exige le mémoire :
absence de document (``text_available`` = 0 après alignement), absence de
signal, signal indéterminé, échec d'extraction.

Alignement : pour un district et un mois ``t``, seul le DERNIER rapport
publié au plus tard le dernier jour du mois ``t`` est utilisable (mois de
publication ≤ t) ; son ancienneté en mois est ajoutée.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditrl.llm.schema import CATEGORIES, INTENSITY_CODE, POLARITY_CODE

DOC_VARIABLES = ("q_share_indeterminate", "q_no_signal", "q_share_failed")
CATEGORY_SUFFIXES = ("unfav", "fav", "v", "present")


def feature_columns() -> list[str]:
    return [f"q_{c}_{s}" for c in CATEGORIES for s in CATEGORY_SUFFIXES] + list(DOC_VARIABLES)


def document_features(segments: pd.DataFrame, signals: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par document.

    ``segments`` : doc_id, sha1 (un segment par ligne, éventuellement répété
    si deux documents ont un segment identique) ; ``signals`` : doc_id,
    category, polarity, intensity, relevance ; ``status`` : sha1, status.
    """
    seg = segments[["doc_id", "sha1"]].merge(status[["sha1", "status"]], on="sha1", how="left")
    per_doc = seg.groupby("doc_id").agg(
        n_segments=("sha1", "size"),
        n_failed=("status", lambda s: int((s == "failed").sum())),
    )
    out = pd.DataFrame(index=per_doc.index)

    # Indicateurs numériques par signal, puis UN regroupement (document, catégorie).
    polarity = signals["polarity"].astype(object)
    v = polarity.map(POLARITY_CODE).astype(float) * signals["intensity"].astype(object).map(INTENSITY_CODE)
    weight = signals["relevance"].astype(float).where(v.notna(), 0.0)  # indéterminé : hors moyenne
    sig = pd.DataFrame({
        "doc_id": signals["doc_id"].astype(object),
        "category": signals["category"].astype(object),
        "unfav": (polarity == "defavorable").astype(float),
        "fav": (polarity == "favorable").astype(float),
        "indet": (polarity == "indeterminee").astype(float),
        "w": weight,
        "wv": (weight * v).fillna(0.0),
        "n": 1.0,
    })  # fmt: skip
    by_cat = sig.groupby(["doc_id", "category"])[["unfav", "fav", "w", "wv", "n"]].sum().unstack("category")

    def metric(name: str, category: str) -> pd.Series:
        if (name, category) not in by_cat.columns:
            return pd.Series(0.0, index=out.index)
        return by_cat[(name, category)].reindex(out.index).fillna(0.0)

    n_seg = per_doc["n_segments"].astype(float)
    for category in CATEGORIES:
        out[f"q_{category}_unfav"] = metric("unfav", category) / n_seg
        out[f"q_{category}_fav"] = metric("fav", category) / n_seg
        w, wv = metric("w", category), metric("wv", category)
        out[f"q_{category}_v"] = (wv / w.where(w > 0)).fillna(0.0)
        out[f"q_{category}_present"] = (metric("n", category) > 0).astype("int8")

    totals = sig.groupby("doc_id")[["n", "indet"]].sum().reindex(out.index).fillna(0.0)
    counts = totals["n"]
    out["q_share_indeterminate"] = (totals["indet"] / counts.where(counts > 0)).fillna(0.0)
    analysed = per_doc["n_segments"] > per_doc["n_failed"]
    out["q_no_signal"] = ((counts == 0) & analysed).astype("int8")
    out["q_share_failed"] = (per_doc["n_failed"] / n_seg).astype(float)
    return out[feature_columns()].reset_index()


def align_monthly(docs: pd.DataFrame, first_t: int, last_t: int, districts: range = range(1, 13)) -> pd.DataFrame:
    """Une ligne par (district, mois t) : dernier document publié au plus tard dans le mois t.

    ``docs`` : doc_id, district, pub_t (indice mensuel de publication) et les
    variables à propager. Les mois sans document antérieur ont
    ``text_available`` = 0 et des variables manquantes.
    """
    grid = pd.DataFrame(
        [(d, t) for d in districts for t in range(first_t, last_t + 1)], columns=["district", "t"]
    )
    docs = docs.sort_values(["pub_t", "doc_id"]).drop_duplicates(["district", "pub_t"], keep="last")
    aligned = pd.merge_asof(
        grid.sort_values("t"), docs.sort_values("pub_t"),
        left_on="t", right_on="pub_t", by="district", direction="backward",
    )  # fmt: skip
    aligned["text_available"] = aligned["doc_id"].notna().astype("int8")
    aligned["doc_age_months"] = (aligned["t"] - aligned["pub_t"]).astype(float)
    return aligned.sort_values(["district", "t"]).reset_index(drop=True)


def month_index_of_dates(dates: pd.Series) -> pd.Series:
    d = pd.to_datetime(dates)
    return (d.dt.year * 12 + d.dt.month - 1).astype(np.int64)
