"""Représentations sémantiques : encodeurs, cache et réduction de dimension.

- ``SentenceTransformerEmbedder`` : BGE-M3 (ou Qwen3-Embedding-0.6B pour la
  comparaison de la Phase 4), en demi-précision sur GPU, vecteurs normalisés.
- ``HashingEmbedder`` : substitut léger et déterministe (sacs de mots hachés),
  utilisé par la configuration ``smoke`` et les tests, sans aucun modèle.

Le cache associe l'empreinte d'un segment à son vecteur, pour un modèle
donné : un segment n'est jamais encodé deux fois.

L'ACP est ajustée sur les SEULS documents de la période d'apprentissage
(règle 3 du plan), puis appliquée à tous les documents.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from creditrl.utils.fileio import atomic_path


class Embedder(Protocol):
    name: str

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Vecteurs normalisés (norme 1), float32, une ligne par texte."""
        ...


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(norms == 0, 1.0, norms)).astype(np.float32)


class HashingEmbedder:
    """Sac de mots haché (fréquences sous-linéaires), sans apprentissage ni modèle."""

    name = "hashing-tf"
    _token = re.compile(r"[a-z]+")

    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float64)
        for row, text in enumerate(texts):
            for token in self._token.findall(text.lower()):
                if len(token) > 2:
                    matrix[row, zlib.crc32(token.encode()) % self.dim] += 1.0
        return _l2_normalize(np.log1p(matrix))


class SentenceTransformerEmbedder:
    """Modèle Sentence-Transformers gelé (inférence seule)."""

    def __init__(self, model_name: str, device: str = "auto", batch_size: int = 32):
        import torch
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)
        if device.startswith("cuda"):
            self.model.half()
        self.model.eval()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )  # fmt: skip
        return np.asarray(vectors, dtype=np.float32)


def make_embedder(name: str, device: str = "auto", batch_size: int = 32) -> Embedder:
    if name == HashingEmbedder.name:
        return HashingEmbedder()
    return SentenceTransformerEmbedder(name, device=device, batch_size=batch_size)


# --------------------------------------------------------------------------- #
#  Cache
# --------------------------------------------------------------------------- #
def model_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]+", "_", name).strip("_")


class EmbeddingCache:
    """Vecteurs indexés par empreinte de segment, pour UN modèle (fichier .npz)."""

    def __init__(self, path: Path):
        self.path = path
        self.vectors: dict[str, np.ndarray] = {}
        if path.is_file():
            with np.load(path, allow_pickle=False) as data:
                self.vectors = dict(zip(data["keys"].tolist(), data["vectors"], strict=True))

    def save(self) -> None:
        keys = sorted(self.vectors)
        matrix = np.stack([self.vectors[k] for k in keys]) if keys else np.zeros((0, 0), np.float32)
        with atomic_path(self.path) as tmp, tmp.open("wb") as handle:
            np.savez(handle, keys=np.array(keys), vectors=matrix)


def embed_with_cache(
    embedder: Embedder,
    texts_by_key: dict[str, str],
    cache: EmbeddingCache,
    batch_size: int = 256,
    log: Callable[[str], None] = lambda _: None,
) -> tuple[dict[str, np.ndarray], int]:
    """Encode les textes absents du cache (sauvegarde après chaque lot) ; renvoie (vecteurs, nb encodés)."""
    missing = [k for k in texts_by_key if k not in cache.vectors]
    for start in range(0, len(missing), batch_size):
        keys = missing[start : start + batch_size]
        vectors = embedder.encode([texts_by_key[k] for k in keys])
        cache.vectors.update(zip(keys, vectors, strict=True))
        cache.save()
        log(f"embeddings {embedder.name} : {min(start + batch_size, len(missing))}/{len(missing)}")
    return {k: cache.vectors[k] for k in texts_by_key}, len(missing)


def document_embeddings(segment_vectors: dict[str, list[np.ndarray]]) -> dict[str, np.ndarray]:
    """Embedding d'un document = moyenne normalisée des embeddings de ses segments."""
    return {
        doc_id: _l2_normalize(np.mean(np.stack(vectors), axis=0, keepdims=True))[0]
        for doc_id, vectors in segment_vectors.items()
    }


# --------------------------------------------------------------------------- #
#  ACP (NumPy, sans dépendance)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PCA:
    mean: np.ndarray
    components: np.ndarray  # (k, D)
    explained_variance_ratio: np.ndarray  # (k,)

    @classmethod
    def fit(cls, X: np.ndarray, n_components: int) -> PCA:
        if len(X) < 2:
            raise ValueError("Au moins deux documents d'apprentissage sont nécessaires pour l'ACP.")
        mean = X.mean(axis=0)
        _, s, vt = np.linalg.svd(X - mean, full_matrices=False)
        k = min(n_components, vt.shape[0])
        components = vt[:k]
        # Signe déterministe : la plus grande composante (en valeur absolue) est positive.
        signs = np.sign(components[np.arange(k), np.abs(components).argmax(axis=1)])
        components = components * signs[:, None]
        variance = s**2
        return cls(mean, components, (variance[:k] / variance.sum()))

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) @ self.components.T).astype(np.float32)
