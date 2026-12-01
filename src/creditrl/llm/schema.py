"""Schéma des signaux qualitatifs et consigne du modèle génératif (chapitre 4).

Le modèle reçoit une consigne système FIXE, identifiée par
``PROMPT_VERSION`` : toute modification de la consigne doit changer la
version, ce qui invalide le cache d'extraction et reste tracé dans les
manifestes. Sa réponse est validée par ``Extraction`` (Pydantic) ; une
réponse non conforme est rejetée et redemandée avec le message d'erreur.
"""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

CATEGORIES = ("financier", "operationnel", "commercial", "sectoriel", "macroeconomique", "institutionnel")
POLARITIES = ("favorable", "neutre", "defavorable", "indeterminee")
INTENSITIES = ("faible", "moyenne", "forte")
SCOPES = ("emprunteur", "sectoriel", "macroeconomique")

# Codage numérique (tableau « codage des signaux qualitatifs » du mémoire).
POLARITY_CODE: dict[str, int | None] = {"favorable": 1, "neutre": 0, "defavorable": -1, "indeterminee": None}
INTENSITY_CODE: dict[str, int] = {"faible": 1, "moyenne": 2, "forte": 3}

Category = Literal["financier", "operationnel", "commercial", "sectoriel", "macroeconomique", "institutionnel"]
Polarity = Literal["favorable", "neutre", "defavorable", "indeterminee"]
Intensity = Literal["faible", "moyenne", "forte"]
Scope = Literal["emprunteur", "sectoriel", "macroeconomique"]


class Signal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Category
    polarity: Polarity
    intensity: Intensity
    relevance: float = Field(ge=0.0, le=1.0, description="Pertinence pour le risque des emprunteurs immobiliers")
    scope: Scope
    description: str = Field(min_length=1, max_length=400)
    evidence: str = Field(min_length=1, description="Passage copié mot pour mot du segment")


class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    signals: list[Signal]


PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """You are a credit risk analyst. You read one excerpt of a Federal Reserve \
Beige Book regional report and extract the qualitative signals that matter for the credit \
risk of residential mortgage borrowers in that region.

Return ONLY a JSON object, with no text before or after it, of the form:
{"signals": [{"category": ..., "polarity": ..., "intensity": ..., "relevance": ..., \
"scope": ..., "description": ..., "evidence": ...}]}

Fields (use exactly these values):
- category: one of
  "financier" (banking, credit conditions, loan demand, delinquencies, defaults, foreclosures),
  "operationnel" (production, manufacturing activity, supply chains, capacity),
  "commercial" (consumer spending, retail sales, demand, tourism),
  "sectoriel" (real estate, housing, construction, agriculture, energy and other sectors),
  "macroeconomique" (employment, wages, prices, inflation, overall activity),
  "institutionnel" (regulation, public policy, taxes, government measures).
- polarity: effect on borrowers' credit risk outlook: "favorable", "neutre", "defavorable", \
or "indeterminee" if the excerpt does not allow a judgement.
- intensity: "faible", "moyenne" or "forte".
- relevance: number between 0 and 1, relevance for the credit risk of residential mortgage \
borrowers (1 = directly relevant, such as house prices or mortgage delinquencies).
- scope: "emprunteur" (about borrowers themselves), "sectoriel" or "macroeconomique".
- description: one short sentence in English summarizing the signal.
- evidence: the exact passage of the excerpt supporting the signal, COPIED WORD FOR WORD \
(no paraphrase, no ellipsis). A signal whose evidence is not in the excerpt is rejected.

Extract at most one signal per distinct fact. Do not invent facts, figures or events. \
If the excerpt contains no relevant signal, return {"signals": []}."""


def build_messages(segment_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Excerpt:\n\"\"\"\n{segment_text}\n\"\"\""},
    ]


def retry_messages(messages: list[dict[str, str]], previous: str, error: str) -> list[dict[str, str]]:
    """Conversation de relance : réponse invalide + message d'erreur de validation."""
    return [
        *messages,
        {"role": "assistant", "content": previous},
        {"role": "user", "content": (
            f"Your answer is invalid: {error}\n"
            "Answer again with ONLY the corrected JSON object, following the required format."
        )},
    ]  # fmt: skip


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_response(raw: str) -> Extraction:
    """Analyse et valide la réponse du modèle ; lève ``ValueError`` avec un message utile."""
    text = _FENCE.sub("", raw.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object found in the answer")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON ({exc.msg} at position {exc.pos})") from exc
    try:
        return Extraction.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()[:5]
        )
        raise ValueError(f"schema violation: {problems}") from exc


_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", " ": " "})


def normalize_for_match(text: str) -> str:
    """Normalisation du contrôle de fidélité : casse, espaces, guillemets et tirets."""
    return re.sub(r"\s+", " ", text.translate(_QUOTES)).strip().lower()


def is_faithful(evidence: str, segment_text: str) -> bool:
    """Le passage justificatif figure-t-il (après normalisation) dans le segment ?"""
    needle = normalize_for_match(evidence).strip(" \"'")
    return bool(needle) and needle in normalize_for_match(segment_text)
