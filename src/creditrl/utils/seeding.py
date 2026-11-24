"""Initialisation des graines aléatoires."""

from __future__ import annotations

import hashlib
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Fixe les graines de ``random``, NumPy et, s'il est installé, PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_rng(seed: int, *keys: object) -> np.random.Generator:
    """Générateur NumPy indépendant, à privilégier dans le code métier.

    Les ``keys`` (par exemple ``"synthetic-freddie", 2007``) dérivent un flux
    aléatoire propre à chaque usage : ajouter ou retirer une année ne modifie
    pas les tirages des autres, et le résultat ne dépend pas de l'ordre
    d'exécution.
    """
    entropy = [int(seed)]
    for key in keys:
        digest = hashlib.sha256(repr(key).encode("utf-8")).digest()
        entropy.append(int.from_bytes(digest[:8], "little"))
    return np.random.default_rng(np.random.SeedSequence(entropy))
