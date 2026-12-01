"""Découpage des documents en segments (chapitre 6, module Frozen LLM).

Segments d'environ ``target_words`` mots (350), coupés en FIN DE PHRASE, avec
un recouvrement d'environ ``overlap_words`` mots (50) entre segments
consécutifs : un signal à cheval sur une frontière figure en entier dans au
moins un segment. Chaque segment reçoit l'empreinte SHA-1 de son texte, qui
sert de clé de cache aux embeddings et aux extractions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from creditrl.utils.hashing import sha1_text

# Fin de phrase : ponctuation forte suivie d'un espace puis d'une majuscule,
# d'un chiffre ou d'un guillemet ouvrant. Évite de couper « U.S. economy ».
_SENTENCE_END = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"”’)]))\s+(?=[A-Z0-9“\"(])")
_ABBREVIATIONS = ("U.S.", "Mr.", "Ms.", "Dr.", "St.", "Inc.", "Co.", "Corp.", "Jan.", "Feb.", "Aug.",
                  "Sept.", "Oct.", "Nov.", "Dec.", "a.m.", "p.m.", "e.g.", "i.e.", "vs.", "No.")  # fmt: skip


@dataclass(frozen=True)
class Segment:
    doc_id: str
    index: int
    text: str

    @property
    def sha1(self) -> str:
        return sha1_text(self.text)

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def split_sentences(paragraph: str) -> list[str]:
    """Phrases d'un paragraphe, sans couper après une abréviation courante."""
    pieces = _SENTENCE_END.split(paragraph.strip())
    sentences: list[str] = []
    for piece in pieces:
        if sentences and sentences[-1].endswith(_ABBREVIATIONS):
            sentences[-1] = f"{sentences[-1]} {piece}"
        else:
            sentences.append(piece)
    return [s for s in sentences if s]


def segment_text(doc_id: str, text: str, target_words: int = 350, overlap_words: int = 50) -> list[Segment]:
    """Découpe un document en segments de phrases entières."""
    if overlap_words >= target_words:
        raise ValueError("Le recouvrement doit être plus court que la taille cible des segments.")
    sentences = [s for para in text.split("\n\n") for s in split_sentences(para)]
    if not sentences:
        return []
    lengths = [len(s.split()) for s in sentences]

    segments: list[Segment] = []
    start = 0
    while start < len(sentences):
        end, words = start, 0
        while end < len(sentences) and (words == 0 or words + lengths[end] <= target_words):
            words += lengths[end]
            end += 1
        segments.append(Segment(doc_id, len(segments), " ".join(sentences[start:end])))
        if end >= len(sentences):
            break
        # Le segment suivant reprend les dernières phrases (≈ overlap_words mots),
        # en avançant toujours d'au moins une phrase.
        back, overlap = end, 0
        while back - 1 > start and overlap + lengths[back - 1] <= overlap_words:
            back -= 1
            overlap += lengths[back]
        start = back
    return segments
