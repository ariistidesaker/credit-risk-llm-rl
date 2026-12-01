"""Extraction des signaux qualitatifs (chapitre 6, module Frozen LLM).

Boucle commune à tout modèle génératif (``extract_with_llm``) :

1. consigne fixe (``schema.build_messages``), décodage glouton ;
2. validation par le schéma Pydantic ; en cas d'échec, relance avec le
   message d'erreur, au plus ``max_retries`` fois ; ensuite le segment est
   marqué ``failed`` (≠ « aucun signal ») ;
3. contrôle de fidélité : tout signal dont le passage justificatif n'est pas
   dans le segment est rejeté (garde contre les hallucinations).

Deux moteurs :
- ``TransformersChatBackend`` : Qwen3-4B-Instruct-2507 gelé (GPU) ;
- ``LexicalRuleExtractor`` : règles lexicales déterministes, substitut de la
  configuration ``smoke`` et des tests (aucun modèle).

Le cache (JSONL, une ligne par segment) est écrit au fil de l'eau : un
traitement interrompu reprend là où il s'était arrêté.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from creditrl.llm.schema import (
    PROMPT_VERSION,
    Category,
    Intensity,
    Polarity,
    Scope,
    Signal,
    build_messages,
    is_faithful,
    parse_response,
    retry_messages,
)
from creditrl.llm.segment import split_sentences

OK, FAILED = "ok", "failed"
Conversation = list[dict[str, str]]


@dataclass
class SegmentResult:
    sha1: str
    status: str  # "ok" | "failed"
    attempts: int
    signals: list[Signal] = field(default_factory=list)
    n_rejected: int = 0  # signaux rejetés par le contrôle de fidélité
    error: str | None = None

    def to_record(self, backend: str) -> dict[str, Any]:
        return {
            "sha1": self.sha1, "backend": backend, "prompt_version": PROMPT_VERSION,
            "status": self.status, "attempts": self.attempts, "n_rejected": self.n_rejected,
            "error": self.error, "signals": [s.model_dump() for s in self.signals],
        }  # fmt: skip

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> SegmentResult:
        return cls(
            sha1=record["sha1"], status=record["status"], attempts=record["attempts"],
            signals=[Signal.model_validate(s) for s in record["signals"]],
            n_rejected=record["n_rejected"], error=record["error"],
        )  # fmt: skip


def fidelity_filter(signals: Sequence[Signal], segment_text: str) -> tuple[list[Signal], int]:
    """Garde les signaux dont le passage justificatif est dans le segment ; renvoie (gardés, nb rejetés)."""
    kept = [s for s in signals if is_faithful(s.evidence, segment_text)]
    return kept, len(signals) - len(kept)


# --------------------------------------------------------------------------- #
#  Modèle génératif
# --------------------------------------------------------------------------- #
class ChatBackend(Protocol):
    name: str

    def generate(self, conversations: Sequence[Conversation]) -> list[str]:
        """Une réponse (texte brut) par conversation, décodage glouton."""
        ...


def extract_with_llm(
    segments: dict[str, str],
    backend: ChatBackend,
    max_retries: int = 2,
    batch_size: int = 8,
    on_result: Callable[[SegmentResult], None] = lambda _: None,
) -> dict[str, SegmentResult]:
    """Extrait les signaux de ``segments`` (empreinte → texte)."""
    results: dict[str, SegmentResult] = {}
    attempts: dict[str, int] = dict.fromkeys(segments, 0)
    pending: dict[str, Conversation] = {sha: build_messages(text) for sha, text in segments.items()}

    for round_ in range(max_retries + 1):
        next_pending: dict[str, Conversation] = {}
        items = list(pending.items())
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            outputs = backend.generate([messages for _, messages in chunk])
            for (sha, messages), raw in zip(chunk, outputs, strict=True):
                attempts[sha] += 1
                try:
                    extraction = parse_response(raw)
                except ValueError as exc:
                    if round_ < max_retries:
                        next_pending[sha] = retry_messages(messages, raw, str(exc))
                    else:
                        result = SegmentResult(sha, FAILED, attempts[sha], error=str(exc))
                        results[sha] = result
                        on_result(result)
                    continue
                kept, rejected = fidelity_filter(extraction.signals, segments[sha])
                result = SegmentResult(sha, OK, attempts[sha], kept, rejected)
                results[sha] = result
                on_result(result)
        pending = next_pending
        if not pending:
            break
    return results


class TransformersChatBackend:
    """Modèle génératif Hugging Face, poids GELÉS, inférence par lots, décodage glouton."""

    def __init__(self, model_name: str, max_new_tokens: int = 768, device: str = "auto", dtype: str = "bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.name = model_name
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=getattr(torch, dtype), device_map=device
        )
        self.model.eval()
        for parameter in self.model.parameters():  # Frozen LLM : aucun gradient
            parameter.requires_grad_(False)
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def generate(self, conversations: Sequence[Conversation]) -> list[str]:
        prompts = [
            self.tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
            for c in conversations
        ]
        batch = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.model.device)
        with self._torch.inference_mode():
            output = self.model.generate(
                **batch, max_new_tokens=self.max_new_tokens, do_sample=False,
                temperature=None, top_p=None, top_k=None, pad_token_id=self.tokenizer.pad_token_id,
            )  # fmt: skip
        generated = output[:, batch["input_ids"].shape[1] :]
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)


# --------------------------------------------------------------------------- #
#  Substitut sans modèle : règles lexicales
# --------------------------------------------------------------------------- #
_CATEGORY_KEYWORDS: tuple[tuple[Category, tuple[str, ...]], ...] = (
    ("financier", ("loan", "credit", "bank", "delinquen", "lending", "mortgage", "default", "foreclos")),
    ("sectoriel", ("real estate", "home", "housing", "construction", "residential", "agricultur", "energy")),
    ("macroeconomique", ("employment", "hiring", "layoff", "wage", "prices", "inflation", "labor", "unemployment")),
    ("commercial", ("retail", "sales", "consumer", "spending", "tourism", "dealer", "demand")),
    ("operationnel", ("manufactur", "production", "factor", "orders", "shipment", "capacity", "supply")),
    ("institutionnel", ("regulat", "government", "policy", "tax", "legislation")),
)
_UP = ("rose", "increas", "grew", "improv", "strong", "expand", "gain", "picked up", "higher", "solid", "robust")
_DOWN = ("declin", "fell", "weak", "decreas", "slow", "deteriorat", "lower", "contract", "soft", "cut")
# Sujets dont la HAUSSE est défavorable (« delinquencies rose »).
_BAD_WHEN_UP = ("delinquen", "foreclos", "layoff", "unemployment", "vacanc", "inventor", "default", "tighten")
_STRONG = ("sharp", "significant", "substantial", "steep", "severe", "strong")
_WEAK = ("slight", "modest", "marginal", "somewhat", "edged")


class LexicalRuleExtractor:
    """Une phrase → au plus un signal, par mots-clés. Déterministe, aucune dépendance."""

    name = "lexical_rules"

    def signals_for(self, text: str) -> list[Signal]:
        signals = []
        for sentence in split_sentences(text):
            low = sentence.lower()
            category: Category | None = next(
                (c for c, words in _CATEGORY_KEYWORDS if any(w in low for w in words)), None
            )
            up, down = sum(w in low for w in _UP), sum(w in low for w in _DOWN)
            if category is None or up + down == 0:
                continue
            if any(w in low for w in _BAD_WHEN_UP):
                up, down = down, up
            polarity: Polarity = "favorable" if up > down else "defavorable" if down > up else "indeterminee"
            intensity: Intensity = (
                "forte" if any(w in low for w in _STRONG) else "faible" if any(w in low for w in _WEAK) else "moyenne"
            )
            relevance = 0.9 if category in ("financier", "sectoriel") else 0.5
            scope: Scope = "macroeconomique" if category == "macroeconomique" else "sectoriel"
            signals.append(Signal(
                category=category, polarity=polarity, intensity=intensity, relevance=relevance,
                scope=scope, description=sentence[:200], evidence=sentence,
            ))  # fmt: skip
        return signals

    def extract(self, segments: dict[str, str], on_result: Callable[[SegmentResult], None] = lambda _: None) -> dict[str, SegmentResult]:
        results = {}
        for sha, text in segments.items():
            kept, rejected = fidelity_filter(self.signals_for(text), text)
            results[sha] = result = SegmentResult(sha, OK, 1, kept, rejected)
            on_result(result)
        return results


# --------------------------------------------------------------------------- #
#  Cache et orchestration
# --------------------------------------------------------------------------- #
class ExtractionCache:
    """JSONL append-only : une ligne par segment traité (lignes tronquées ignorées)."""

    def __init__(self, path: Path):
        self.path = path
        self.results: dict[str, SegmentResult] = {}
        self.n_corrupt_lines = 0
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    result = SegmentResult.from_record(json.loads(line))
                except (json.JSONDecodeError, KeyError, ValueError):
                    self.n_corrupt_lines += 1  # ex. dernière ligne d'un arrêt brutal
                    continue
                self.results[result.sha1] = result

    def appender(self, backend: str) -> Callable[[SegmentResult], None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)

        def append(result: SegmentResult) -> None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result.to_record(backend), ensure_ascii=False) + "\n")
            self.results[result.sha1] = result

        return append


def cache_filename(backend_name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9.-]+", "_", backend_name).strip("_")
    return f"extractions_{slug}_{PROMPT_VERSION}.jsonl"


def run_extraction(
    segments: dict[str, str],
    extractor: LexicalRuleExtractor | ChatBackend,
    cache: ExtractionCache,
    max_retries: int = 2,
    batch_size: int = 8,
) -> tuple[dict[str, SegmentResult], int]:
    """Traite les segments absents du cache ; renvoie (résultats de tous les segments, nb traités)."""
    todo = {sha: text for sha, text in segments.items() if sha not in cache.results}
    append = cache.appender(extractor.name)
    if todo:
        if isinstance(extractor, LexicalRuleExtractor):
            extractor.extract(todo, on_result=append)
        else:
            extract_with_llm(todo, extractor, max_retries=max_retries, batch_size=batch_size, on_result=append)
    return {sha: cache.results[sha] for sha in segments}, len(todo)


def make_extractor(name: str, max_new_tokens: int = 768, device: str = "auto", dtype: str = "bfloat16") -> LexicalRuleExtractor | ChatBackend:
    if name == LexicalRuleExtractor.name:
        return LexicalRuleExtractor()
    return TransformersChatBackend(name, max_new_tokens=max_new_tokens, device=device, dtype=dtype)
