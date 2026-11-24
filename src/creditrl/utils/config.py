"""Chargement des configurations YAML avec héritage.

Une expérience est entièrement décrite par un fichier de configuration et
une version du code. Un fichier peut hériter d'un autre avec la clé
``inherits`` (chemin relatif au fichier courant) et ne redéfinir que les
paramètres qui changent :

    # configs/smoke.yaml
    inherits: default.yaml
    data: {synthetic: true}

Règles de fusion : les dictionnaires sont fusionnés récursivement ; toute
autre valeur (y compris une liste) remplace entièrement celle du parent.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

INHERIT_KEY = "inherits"
SOURCE_KEY = "_source"


class ConfigError(ValueError):
    """Configuration introuvable, invalide ou héritage cyclique."""


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Fusionne ``override`` dans une copie de ``base``."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _load_with_inheritance(path: Path, chain: tuple[Path, ...]) -> dict[str, Any]:
    path = path.resolve()
    if path in chain:
        cycle = " -> ".join(p.name for p in (*chain, path))
        raise ConfigError(f"Héritage cyclique entre configurations : {cycle}")
    if not path.is_file():
        raise ConfigError(f"Fichier de configuration introuvable : {path}")

    with path.open(encoding="utf-8") as handle:
        try:
            data = yaml.safe_load(handle) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"YAML invalide dans {path} : {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} doit contenir un dictionnaire YAML à la racine.")

    parent = data.pop(INHERIT_KEY, None)
    if parent is None:
        return data
    if not isinstance(parent, str):
        raise ConfigError(f"'{INHERIT_KEY}' doit être un chemin de fichier dans {path}.")
    base = _load_with_inheritance(path.parent / parent, (*chain, path))
    return deep_merge(base, data)


def parse_override(item: str) -> tuple[list[str], Any]:
    """Analyse une surcharge ``cle.sous_cle=valeur`` (valeur interprétée en YAML)."""
    key, sep, raw_value = item.partition("=")
    key = key.strip()
    if not sep or not key or any(not part for part in key.split(".")):
        raise ConfigError(f"Surcharge invalide '{item}' : format attendu cle.sous_cle=valeur")
    try:
        value = yaml.safe_load(raw_value) if raw_value.strip() else None
    except yaml.YAMLError as exc:
        raise ConfigError(f"Valeur invalide dans la surcharge '{item}' : {exc}") from exc
    return key.split("."), value


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Applique des surcharges en ligne de commande, sans modifier ``cfg``."""
    result = copy.deepcopy(cfg)
    for item in overrides:
        keys, value = parse_override(item)
        node = result
        for key in keys[:-1]:
            child = node.get(key)
            if child is None:
                child = node[key] = {}
            elif not isinstance(child, dict):
                raise ConfigError(f"Surcharge '{item}' : '{key}' n'est pas une section.")
            node = child
        node[keys[-1]] = value
    return result


def load_config(path: str | Path, overrides: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
    """Charge une configuration, résout l'héritage et applique les surcharges.

    Le chemin du fichier source est conservé sous la clé ``_source`` pour
    les manifestes.
    """
    cfg = _load_with_inheritance(Path(path), ())
    cfg = apply_overrides(cfg, overrides)
    cfg[SOURCE_KEY] = str(Path(path).resolve())
    return cfg


_MISSING = object()


def get(cfg: dict[str, Any], dotted_key: str, default: Any = _MISSING) -> Any:
    """Lit une valeur par clé pointée (``get(cfg, "data.split.train_end")``).

    Sans valeur par défaut, une clé absente lève ``ConfigError`` : une
    expérience ne doit jamais tourner avec un paramètre deviné.
    """
    node: Any = cfg
    for key in dotted_key.split("."):
        if not isinstance(node, dict) or key not in node:
            if default is _MISSING:
                raise ConfigError(f"Paramètre manquant dans la configuration : {dotted_key}")
            return default
        node = node[key]
    return node


def config_hash(cfg: dict[str, Any]) -> str:
    """Empreinte SHA-256 du contenu de la configuration (hors clé ``_source``)."""
    content = {k: v for k, v in cfg.items() if k != SOURCE_KEY}
    payload = json.dumps(content, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
