"""Étape ``creditrl text`` (Phase 3) : Beige Book → variables mensuelles par district.

Entrée : ``<interim>/beigebook.jsonl`` (Phase 2).

Sorties dans ``<interim>/text/`` :
- ``segments.parquet``        un segment par ligne (doc, rang, empreinte, texte) ;
- ``segment_status.parquet``  statut d'extraction de chaque segment ;
- ``signals.parquet``         tous les signaux retenus, avec leur passage justificatif ;
- ``doc_embeddings.parquet``  composantes principales de chaque document
                              (``pca_dim_grid`` max ; la Phase 6 garde les d premières) ;
- ``doc_embeddings_alt.parquet``  embeddings bruts de l'encodeur de comparaison (Phase 4) ;
- ``text_features.parquet``   table district × mois (embeddings + signaux quantifiés +
                              ancienneté du rapport), jointe aux prêts en Phase 5.

Et ``<artifacts>/annotation/annotation_sample.csv`` : échantillon à annoter à
la main (Phase 4), JAMAIS écrasé une fois créé.

Caches (``<interim>/text_cache/``) : embeddings par modèle, extractions par
modèle et version de consigne ; une relance ne recalcule rien.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from creditrl.llm import embed, extract, quantify
from creditrl.llm.schema import PROMPT_VERSION
from creditrl.llm.segment import segment_text
from creditrl.pipeline import OK, StepResult
from creditrl.utils import config as config_utils
from creditrl.utils.fileio import atomic_path
from creditrl.utils.months import parse_month
from creditrl.utils.paths import Paths
from creditrl.utils.seeding import make_rng

TEXT_DIRNAME = "text"
CACHE_DIRNAME = "text_cache"
ANNOTATION_COLUMNS_TO_FILL = ("annotation_json", "annotateur", "commentaire")


def _write_parquet(df: pd.DataFrame, path: Path) -> Path:
    with atomic_path(path) as tmp:
        df.to_parquet(tmp, index=False)
    return path


def _load_documents(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{path} introuvable : lancez d'abord `creditrl beigebook`.")
    docs = pd.DataFrame([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()])
    docs["pub_t"] = quantify.month_index_of_dates(docs["pub_date"])
    return docs


def _segments_table(docs: pd.DataFrame, target: int, overlap: int) -> pd.DataFrame:
    rows = []
    columns = (docs[c].tolist() for c in ("doc_id", "district", "pub_date", "pub_t", "text"))
    for doc_id, district, pub_date, pub_t, text in zip(*columns, strict=True):
        for seg in segment_text(str(doc_id), str(text), target, overlap):
            rows.append((doc_id, district, pub_date, int(pub_t), seg.index, seg.sha1, seg.n_words, seg.text))
    return pd.DataFrame(rows, columns=["doc_id", "district", "pub_date", "pub_t", "seg_index", "sha1", "n_words", "text"])


def _doc_embeddings(segments: pd.DataFrame, vectors: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    by_doc: dict[str, list[np.ndarray]] = defaultdict(list)
    for doc_id, sha in zip(segments["doc_id"], segments["sha1"], strict=True):
        by_doc[doc_id].append(vectors[sha])
    doc_vectors = embed.document_embeddings(by_doc)
    doc_ids = sorted(doc_vectors)
    return doc_ids, np.stack([doc_vectors[d] for d in doc_ids])


def _annotation_sample(segments: pd.DataFrame, results: dict[str, extract.SegmentResult], n: int, seed: int, path: Path) -> str:
    """Échantillon à annoter ; jamais écrasé (les annotations humaines sont précieuses)."""
    if path.exists():
        return "existant, conservé"
    unique = segments.drop_duplicates("sha1").reset_index(drop=True)
    rng = make_rng(seed, "annotation-sample")
    picked = unique.iloc[np.sort(rng.choice(len(unique), size=min(n, len(unique)), replace=False))]
    sample = pd.DataFrame({
        "sample_id": range(1, len(picked) + 1),
        "doc_id": picked["doc_id"].to_numpy(),
        "district": picked["district"].to_numpy(),
        "pub_date": picked["pub_date"].to_numpy(),
        "sha1": picked["sha1"].to_numpy(),
        "segment_text": picked["text"].to_numpy(),
        "extraction_status": [results[s].status for s in picked["sha1"]],
        "extracted_json": [json.dumps([x.model_dump() for x in results[s].signals], ensure_ascii=False) for s in picked["sha1"]],
        **{col: "" for col in ANNOTATION_COLUMNS_TO_FILL},
    })  # fmt: skip
    with atomic_path(path) as tmp:
        sample.to_csv(tmp, index=False, encoding="utf-8")
    return "créé"


def run(cfg: dict[str, Any], *, log: Callable[[str], None] = print, **_: Any) -> StepResult:
    get = config_utils.get
    paths = Paths.from_config(cfg)
    seed = int(get(cfg, "seed"))
    out_dir = paths.interim / TEXT_DIRNAME
    cache_dir = paths.interim / CACHE_DIRNAME
    device = str(get(cfg, "text.device", "auto"))

    docs = _load_documents(paths.interim / "beigebook.jsonl")
    segments = _segments_table(docs, int(get(cfg, "text.segment_words")), int(get(cfg, "text.overlap_words")))
    texts = dict(zip(segments["sha1"], segments["text"], strict=False))  # segments identiques : même clé
    log(f"{len(docs)} documents, {len(segments)} segments ({len(texts)} distincts)")

    # --- Embeddings + ACP ajustée sur l'apprentissage ---------------------------
    embedder_name = str(get(cfg, "text.embedder"))
    embedder = embed.make_embedder(embedder_name, device=device, batch_size=int(get(cfg, "text.embed_batch_size", 32)))
    emb_cache = embed.EmbeddingCache(cache_dir / f"embeddings_{embed.model_slug(embedder_name)}.npz")
    vectors, n_encoded = embed.embed_with_cache(embedder, texts, emb_cache, log=log)
    doc_ids, doc_matrix = _doc_embeddings(segments, vectors)

    pub_t = docs.set_index("doc_id")["pub_t"]
    train_end = parse_month(get(cfg, "data.split.train_end"))
    train_mask = (pub_t.reindex(doc_ids) <= train_end).to_numpy()
    max_dim = max(int(d) for d in get(cfg, "text.pca_dim_grid"))
    pca = embed.PCA.fit(doc_matrix[train_mask], max_dim)
    components = pca.transform(doc_matrix)
    emb_cols = [f"emb_{i:02d}" for i in range(components.shape[1])]
    doc_emb = pd.DataFrame(components, columns=emb_cols)
    doc_emb.insert(0, "doc_id", doc_ids)

    alt_name = get(cfg, "text.embedder_alt", None)
    alt_stats: dict[str, Any] = {}
    if alt_name:
        alt = embed.make_embedder(str(alt_name), device=device, batch_size=int(get(cfg, "text.embed_batch_size", 32)))
        alt_cache = embed.EmbeddingCache(cache_dir / f"embeddings_{embed.model_slug(str(alt_name))}.npz")
        alt_vectors, alt_encoded = embed.embed_with_cache(alt, texts, alt_cache, log=log)
        alt_ids, alt_matrix = _doc_embeddings(segments, alt_vectors)
        alt_df = pd.DataFrame(alt_matrix, columns=[f"alt_{i:04d}" for i in range(alt_matrix.shape[1])])
        alt_df.insert(0, "doc_id", alt_ids)
        _write_parquet(alt_df, out_dir / "doc_embeddings_alt.parquet")
        alt_stats = {"model": alt_name, "dim": int(alt_matrix.shape[1]), "segments_encoded": alt_encoded}

    # --- Extraction des signaux ----------------------------------------------
    generator_name = str(get(cfg, "text.generator"))
    extractor = extract.make_extractor(
        generator_name, max_new_tokens=int(get(cfg, "text.max_new_tokens", 768)),
        device=device, dtype=str(get(cfg, "text.dtype", "bfloat16")),
    )  # fmt: skip
    ext_cache = extract.ExtractionCache(cache_dir / extract.cache_filename(generator_name))
    results, n_extracted = extract.run_extraction(
        texts, extractor, ext_cache,
        max_retries=int(get(cfg, "text.max_retries")), batch_size=int(get(cfg, "text.extract_batch_size", 8)),
    )  # fmt: skip

    status = pd.DataFrame(
        [(sha, r.status, r.attempts, len(r.signals), r.n_rejected, r.error) for sha, r in results.items()],
        columns=["sha1", "status", "attempts", "n_signals", "n_rejected", "error"],
    )
    seg_keys = segments[["doc_id", "seg_index", "sha1"]]
    signal_rows = [
        {"sha1": sha, **signal.model_dump()} for sha, r in results.items() for signal in r.signals
    ]
    signals = pd.DataFrame(signal_rows, columns=["sha1", "category", "polarity", "intensity", "relevance", "scope", "description", "evidence"])
    signals = seg_keys.merge(signals, on="sha1", how="inner")

    # --- Quantification et alignement ------------------------------------------
    doc_q = quantify.document_features(segments, signals, status)
    doc_table = docs[["doc_id", "district", "pub_date", "pub_t"]].merge(doc_emb, on="doc_id").merge(doc_q, on="doc_id")
    first_t = int(docs["pub_t"].min())
    last_t = parse_month(get(cfg, "data.observation_end"))
    features = quantify.align_monthly(doc_table, first_t, last_t)

    outputs = [
        _write_parquet(segments, out_dir / "segments.parquet"),
        _write_parquet(status, out_dir / "segment_status.parquet"),
        _write_parquet(signals, out_dir / "signals.parquet"),
        _write_parquet(doc_emb, out_dir / "doc_embeddings.parquet"),
        _write_parquet(features, out_dir / "text_features.parquet"),
    ]
    annotation = _annotation_sample(
        segments, results, int(get(cfg, "text.annotation_sample")), seed,
        paths.artifacts / "annotation" / "annotation_sample.csv",
    )  # fmt: skip

    stats = _statistics(docs, segments, status, signals, pca, max_dim, features, train_mask)
    stats.update({
        "embedder": embedder_name, "generator": generator_name, "prompt_version": PROMPT_VERSION,
        "generator_revision": getattr(extractor, "revision", None),
        "segments_encoded": n_encoded, "segments_extracted": n_extracted,
        "extraction_cache_corrupt_lines": ext_cache.n_corrupt_lines,
        "embedder_alt": alt_stats, "annotation_sample": annotation,
    })  # fmt: skip
    message = (
        f"{stats['n_segments']} segments, {stats['n_signals']} signaux, "
        f"échecs {stats['share_failed']:.1%}, rejets de fidélité {stats['share_rejected_fidelity']:.1%}"
    )
    return StepResult(OK, outputs=outputs, stats=stats, message=message)


def _statistics(docs, segments, status, signals, pca, max_dim, features, train_mask) -> dict[str, Any]:
    produced = int(status["n_signals"].sum() + status["n_rejected"].sum())
    return {
        "n_documents": int(len(docs)),
        "n_documents_train_for_pca": int(train_mask.sum()),
        "n_segments": int(len(segments)),
        "n_distinct_segments": int(segments["sha1"].nunique()),
        "segment_words": {
            "mean": round(float(segments["n_words"].mean()), 1),
            "min": int(segments["n_words"].min()), "max": int(segments["n_words"].max()),
        },  # fmt: skip
        "segments_per_document": round(len(segments) / max(len(docs), 1), 2),
        "share_valid_first_try": round(float(((status["status"] == "ok") & (status["attempts"] == 1)).mean()), 4),
        "share_failed": round(float((status["status"] == "failed").mean()), 4),
        "n_signals": int(len(signals)),
        "share_rejected_fidelity": round(float(status["n_rejected"].sum() / produced), 4) if produced else 0.0,
        "signals_by_category": dict(Counter(signals["category"])),
        "signals_by_polarity": dict(Counter(signals["polarity"])),
        "pca_explained_variance": {
            str(d): round(float(pca.explained_variance_ratio[:d].sum()), 4)
            for d in (16, 32, 64) if d <= max_dim
        },  # fmt: skip
        "text_features_rows": int(len(features)),
        "months_without_document": int((features["text_available"] == 0).sum()),
        "doc_age_months_max": float(features["doc_age_months"].max()),
    }
