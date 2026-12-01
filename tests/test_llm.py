"""Phase 3 : module Frozen LLM, testé sans aucun modèle (faux modèle génératif)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from creditrl.llm import embed, extract, quantify
from creditrl.llm.schema import (
    CATEGORIES,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_messages,
    is_faithful,
    parse_response,
)
from creditrl.llm.segment import segment_text, split_sentences
from creditrl.utils.months import parse_month

# --- Segmentation ----------------------------------------------------------- #


def _doc(n_sentences: int, words: int = 20) -> str:
    sentences = [f"Sentence {i} " + " ".join(["word"] * (words - 2)) + "." for i in range(n_sentences)]
    return " ".join(sentences[: n_sentences // 2]) + "\n\n" + " ".join(sentences[n_sentences // 2 :])


def test_split_sentences_keeps_abbreviations():
    text = "The U.S. economy grew. Activity in St. Louis rose 3.5 percent. “Demand is firm,” one said. Prices fell."
    assert split_sentences(text) == [
        "The U.S. economy grew.", "Activity in St. Louis rose 3.5 percent.", "“Demand is firm,” one said.", "Prices fell.",
    ]  # fmt: skip


def test_segments_respect_size_overlap_and_sentences():
    segments = segment_text("d1", _doc(60), target_words=350, overlap_words=50)
    assert [s.index for s in segments] == list(range(len(segments)))
    assert all(s.n_words <= 350 for s in segments)
    for prev, nxt in zip(segments, segments[1:]):
        shared = [s for s in split_sentences(nxt.text) if s in split_sentences(prev.text)]
        assert 1 <= sum(len(s.split()) for s in shared) <= 50, "recouvrement de ≈ 50 mots en phrases entières"
    words = {w for s in segments for w in split_sentences(s.text)}
    assert words == set(split_sentences(_doc(60).replace("\n\n", " "))), "aucune phrase perdue"


def test_segment_hash_identifies_text():
    a, b = segment_text("d1", "Prices rose."), segment_text("d2", "Prices rose.")
    assert a[0].sha1 == b[0].sha1 and len(a[0].sha1) == 40


def test_long_sentence_and_empty_text():
    long = " ".join(["word"] * 500) + "."
    assert [s.n_words for s in segment_text("d", long)] == [500]
    assert segment_text("d", "   ") == []
    with pytest.raises(ValueError):
        segment_text("d", "x.", target_words=50, overlap_words=50)


# --- Schéma, analyse, fidélité ------------------------------------------------ #

SEGMENT = "Home sales declined sharply. Banks reported “rising delinquencies” on mortgages – overall."
GOOD = {"category": "financier", "polarity": "defavorable", "intensity": "forte", "relevance": 0.9,
        "scope": "sectoriel", "description": "Mortgage delinquencies are rising.",
        "evidence": 'Banks reported "rising delinquencies" on mortgages - overall'}  # fmt: skip


def test_parse_response_accepts_fenced_json_and_reports_errors():
    assert len(parse_response(f"```json\n{json.dumps({'signals': [GOOD]})}\n```").signals) == 1
    assert parse_response('Voici : {"signals": []} merci').signals == []
    with pytest.raises(ValueError, match="no JSON"):
        parse_response("aucun json")
    with pytest.raises(ValueError, match="invalid JSON"):
        parse_response('{"signals": [}')
    with pytest.raises(ValueError, match="signals.0.category"):
        parse_response(json.dumps({"signals": [{**GOOD, "category": "autre"}]}))
    with pytest.raises(ValueError, match="relevance"):
        parse_response(json.dumps({"signals": [{**GOOD, "relevance": 1.5}]}))


def test_fidelity_normalizes_quotes_dashes_case_and_spaces():
    assert is_faithful(GOOD["evidence"], SEGMENT)
    assert is_faithful("HOME   SALES declined sharply", SEGMENT)
    assert not is_faithful("Home sales collapsed", SEGMENT)
    assert not is_faithful('""', SEGMENT)


def test_prompt_is_versioned_and_lists_all_categories():
    assert PROMPT_VERSION == "v1"
    assert all(f'"{c}"' in SYSTEM_PROMPT for c in CATEGORIES)
    assert build_messages("abc")[1]["content"].count("abc") == 1


# --- Boucle d'extraction avec un faux modèle ---------------------------------- #


class FakeLLM:
    """Répond selon un script par segment : liste de réponses successives."""

    name = "fake-llm"

    def __init__(self, scripts: dict[str, list[str]]):
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, conversations):
        answers = []
        for conversation in conversations:
            self.calls.append(conversation)
            excerpt = conversation[1]["content"]
            key = next(k for k in self.scripts if k in excerpt)
            answers.append(self.scripts[key].pop(0))
        return answers


def test_extraction_retries_then_validates_or_fails():
    ok_json = json.dumps({"signals": [GOOD]})
    invented = json.dumps({"signals": [GOOD, {**GOOD, "evidence": "Prices exploded overnight"}]})
    segments = {"s1": "A " + SEGMENT, "s2": "B " + SEGMENT, "s3": "C " + SEGMENT, "s4": "D " + SEGMENT}
    llm = FakeLLM({
        "A Home": [ok_json],                              # valide du premier coup
        "B Home": ["pas du json", ok_json],               # valide à la relance
        "C Home": ["x", "y", "z"],                        # échoue 3 fois → failed
        "D Home": [invented],                             # un signal inventé → rejeté
    })  # fmt: skip
    seen = []
    results = extract.extract_with_llm(segments, llm, max_retries=2, batch_size=3, on_result=seen.append)

    assert (results["s1"].status, results["s1"].attempts, len(results["s1"].signals)) == ("ok", 1, 1)
    assert (results["s2"].status, results["s2"].attempts) == ("ok", 2)
    assert (results["s3"].status, results["s3"].attempts, results["s3"].signals) == ("failed", 3, [])
    assert "no JSON" in results["s3"].error
    assert (len(results["s4"].signals), results["s4"].n_rejected) == (1, 1)
    assert len(seen) == 4
    retry = next(c for c in llm.calls if "B Home" in c[1]["content"] and len(c) > 2)
    assert retry[2] == {"role": "assistant", "content": "pas du json"}
    assert "invalid" in retry[3]["content"]


def test_extraction_cache_resumes_and_skips_corrupt_lines(tmp_path):
    path = tmp_path / extract.cache_filename("fake-llm")
    assert path.name == f"extractions_fake-llm_{PROMPT_VERSION}.jsonl"
    llm = FakeLLM({"A Home": [json.dumps({"signals": [GOOD]})]})
    cache = extract.ExtractionCache(path)
    results, n = extract.run_extraction({"s1": "A " + SEGMENT}, llm, cache)
    assert n == 1 and results["s1"].signals[0].category == "financier"

    with path.open("a") as handle:
        handle.write('{"sha1": "tronqu')  # arrêt brutal en pleine écriture
    reloaded = extract.ExtractionCache(path)
    assert reloaded.n_corrupt_lines == 1
    results, n = extract.run_extraction({"s1": "A " + SEGMENT}, FakeLLM({}), reloaded)
    assert n == 0 and results["s1"].signals[0].evidence == GOOD["evidence"]


def test_lexical_extractor_signals_are_faithful_and_directional():
    text = ("Mortgage delinquencies rose sharply. Retail sales increased modestly. "
            "Manufacturing activity declined. The weather was pleasant.")  # fmt: skip
    signals = extract.LexicalRuleExtractor().signals_for(text)
    by_cat = {s.category: s for s in signals}
    assert by_cat["financier"].polarity == "defavorable" and by_cat["financier"].intensity == "forte"
    assert by_cat["commercial"].polarity == "favorable" and by_cat["commercial"].intensity == "faible"
    assert by_cat["operationnel"].polarity == "defavorable"
    assert len(signals) == 3
    assert all(is_faithful(s.evidence, text) for s in signals)


# --- Embeddings, cache, ACP ----------------------------------------------------- #


def test_hashing_embedder_is_deterministic_and_normalized():
    vectors = embed.HashingEmbedder().encode(["home sales fell", "home sales fell", "factory orders rose"])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.array_equal(vectors[0], vectors[1]) and not np.array_equal(vectors[0], vectors[2])


def test_embedding_cache_avoids_recomputation(tmp_path):
    class Counting(embed.HashingEmbedder):
        calls = 0

        def encode(self, texts):
            Counting.calls += len(texts)
            return super().encode(texts)

    path = tmp_path / "emb.npz"
    _, n = embed.embed_with_cache(Counting(), {"a": "home sales", "b": "orders"}, embed.EmbeddingCache(path))
    assert n == 2
    vectors, n = embed.embed_with_cache(Counting(), {"a": "home sales", "c": "prices"}, embed.EmbeddingCache(path))
    assert n == 1 and Counting.calls == 3 and set(vectors) == {"a", "c"}


def test_pca_is_fit_on_train_only_and_has_deterministic_sign():
    rng = np.random.default_rng(0)
    train, other = rng.normal(size=(40, 10)), rng.normal(loc=5.0, size=(5, 10))
    pca = embed.PCA.fit(train, 3)
    assert np.allclose(pca.mean, train.mean(axis=0)), "moyenne des seules données d'apprentissage"
    assert np.allclose(embed.PCA.fit(train, 3).components, pca.components)
    assert np.allclose(embed.PCA.fit(-train, 3).components, pca.components), "signe indépendant de l'orientation"
    assert pca.transform(other).shape == (5, 3)
    assert np.all(np.diff(pca.explained_variance_ratio) <= 0)


# --- Étape complète ----------------------------------------------------------- #


def test_text_step_outputs_and_preserves_annotations(configs_dir, tmp_path):
    from typer.testing import CliRunner

    from creditrl.cli import app

    args = ["-c", str(configs_dir / "smoke.yaml"), "--set", f"paths.root={tmp_path}",
            "--set", "text.beigebook_years=[2008, 2011]"]  # fmt: skip
    runner = CliRunner()
    for step in ("synth", "beigebook", "text"):
        result = runner.invoke(app, [step, *args])
        assert result.exit_code == 0, result.output

    text_dir = tmp_path / "data/smoke/interim/text"
    features = pd.read_parquet(text_dir / "text_features.parquet")
    assert len(features) == 12 * (parse_month("2015-12") - parse_month("2008-01") + 1)
    assert {"emb_00", "emb_63", "q_financier_v", "doc_age_months", "text_available"} <= set(features.columns)
    signals = pd.read_parquet(text_dir / "signals.parquet")
    segment_text_by_sha = pd.read_parquet(text_dir / "segments.parquet").drop_duplicates("sha1").set_index("sha1")["text"]
    assert all(is_faithful(e, segment_text_by_sha[s]) for s, e in zip(signals["sha1"], signals["evidence"]))

    # Le fichier d'annotation se lit TOUJOURS en texte (colonnes vides sinon lues comme nombres).
    sample_path = tmp_path / "artifacts/smoke/annotation/annotation_sample.csv"
    sample = pd.read_csv(sample_path, dtype=str, keep_default_na=False)
    assert len(sample) == 20 and {"annotation_json", "annotateur", "commentaire"} <= set(sample.columns)
    sample.loc[0, "annotateur"] = "A. S."  # annotation manuelle en cours
    sample.to_csv(sample_path, index=False)

    result = runner.invoke(app, ["text", *args])
    assert result.exit_code == 0, result.output
    reread = pd.read_csv(sample_path, dtype=str, keep_default_na=False)
    assert reread.loc[0, "annotateur"] == "A. S.", "l'annotation ne doit jamais être écrasée"
    manifest = json.loads((tmp_path / "artifacts/smoke/manifests/manifest_text.json").read_text())
    assert manifest["stats"]["annotation_sample"] == "existant, conservé"
    assert manifest["stats"]["segments_encoded"] == 0 and manifest["stats"]["segments_extracted"] == 0


# --- Quantification et alignement ---------------------------------------------- #


def test_document_features_exact_values():
    segments = pd.DataFrame({"doc_id": ["d1", "d1", "d2", "d3"], "sha1": ["a", "b", "c", "e"]})
    status = pd.DataFrame({"sha1": ["a", "b", "c", "e"], "status": ["ok", "ok", "ok", "failed"]})
    signals = pd.DataFrame([
        ("d1", "financier", "defavorable", "forte", 1.0),     # v = -3, w = 1
        ("d1", "financier", "favorable", "faible", 0.5),      # v = +1, w = 0.5
        ("d1", "financier", "indeterminee", "moyenne", 0.9),  # hors moyenne
        ("d1", "commercial", "favorable", "moyenne", 0.2),    # v = +2
    ], columns=["doc_id", "category", "polarity", "intensity", "relevance"])  # fmt: skip
    f = quantify.document_features(segments, signals, status).set_index("doc_id")

    assert f.loc["d1", "q_financier_unfav"] == pytest.approx(1 / 2)  # densité : 1 signal / 2 segments
    assert f.loc["d1", "q_financier_fav"] == pytest.approx(1 / 2)
    assert f.loc["d1", "q_financier_v"] == pytest.approx((1.0 * -3 + 0.5 * 1) / 1.5)
    assert f.loc["d1", "q_financier_present"] == 1
    assert f.loc["d1", "q_commercial_v"] == pytest.approx(2.0)
    assert f.loc["d1", "q_sectoriel_present"] == 0 and f.loc["d1", "q_sectoriel_v"] == 0
    assert f.loc["d1", "q_share_indeterminate"] == pytest.approx(1 / 4)
    # d2 : analysé sans signal ; d3 : extraction en échec (≠ absence de signal).
    assert (f.loc["d2", "q_no_signal"], f.loc["d2", "q_share_failed"]) == (1, 0.0)
    assert (f.loc["d3", "q_no_signal"], f.loc["d3", "q_share_failed"]) == (0, 1.0)
    assert list(f.columns) == quantify.feature_columns()


def test_alignment_never_uses_a_future_report():
    t = parse_month
    docs = pd.DataFrame({
        "doc_id": ["2008-04-16_01", "2008-06-11_01", "2008-04-16_02"],
        "district": [1, 1, 2],
        "pub_t": [t("2008-04"), t("2008-06"), t("2008-04")],
        "x": [10.0, 20.0, 30.0],
    })  # fmt: skip
    aligned = quantify.align_monthly(docs, t("2008-03"), t("2008-07"), districts=range(1, 3)).set_index(["district", "t"])
    assert aligned.loc[(1, t("2008-03")), "text_available"] == 0          # avant la 1re publication
    assert np.isnan(aligned.loc[(1, t("2008-03")), "x"])
    assert aligned.loc[(1, t("2008-04")), "doc_id"] == "2008-04-16_01"    # publié dans le mois → utilisable
    assert aligned.loc[(1, t("2008-05")), "doc_age_months"] == 1
    assert aligned.loc[(1, t("2008-06")), "x"] == 20.0                    # nouveau rapport
    assert aligned.loc[(2, t("2008-07")), "doc_id"] == "2008-04-16_02"    # pas de mélange entre districts
    assert aligned.loc[(2, t("2008-07")), "doc_age_months"] == 3
    assert len(aligned) == 2 * 5
