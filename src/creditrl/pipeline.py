"""Registre des étapes du pipeline.

Chaque étape lit les artefacts de la précédente, écrit les siens et un
manifeste JSON. Les étapes non encore développées sont enregistrées comme
« à implémenter » : elles écrivent un manifeste de statut
``not_implemented``, ce qui permet de faire tourner la chaîne complète dès
la Phase 0 et de brancher chaque étape au fur et à mesure.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from creditrl.utils.manifest import write_manifest
from creditrl.utils.paths import Paths
from creditrl.utils.seeding import set_global_seed

OK = "ok"
NOT_IMPLEMENTED = "not_implemented"
ERROR = "error"


@dataclass
class StepResult:
    status: str
    outputs: list[Path] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    message: str = ""


StepFunc = Callable[..., StepResult]


@dataclass(frozen=True)
class Step:
    name: str
    phase: str
    description: str
    func: StepFunc


def _not_implemented(phase: str) -> StepFunc:
    def run(cfg: dict[str, Any], **_: Any) -> StepResult:
        return StepResult(NOT_IMPLEMENTED, message=f"Phase {phase}")

    return run


def _lazy(module: str, attr: str = "run") -> StepFunc:
    """Étape implémentée dans ``module.attr``, importé seulement à l'exécution.

    L'import différé évite les imports circulaires (les modules d'étape
    importent ``StepResult`` d'ici) et garde ``creditrl --help`` rapide même
    quand une étape dépend de bibliothèques lourdes (torch, transformers).
    """

    def run(cfg: dict[str, Any], **options: Any) -> StepResult:
        return getattr(importlib.import_module(module), attr)(cfg, **options)

    run.__qualname__ = f"{module}.{attr}"
    return run


_STEPS = (
    Step("synth", "0", "Génère les données synthétiques de test (configuration smoke)", _lazy("creditrl.data.synthetic")),
    Step("prepare", "1", "Lit Freddie Mac : panel mensuel, issues des prêts, découpage", _lazy("creditrl.data.freddie")),
    Step("beigebook", "2", "Collecte et découpe les rapports du Beige Book par district", _lazy("creditrl.data.beigebook")),
    Step("text", "3", "Segmentation, embeddings, extraction et quantification des signaux", _lazy("creditrl.llm.step")),
    Step("features", "5", "Construit la table multimodale prêt x mois et les étiquettes", _not_implemented("5")),
    Step("pd", "6", "Entraîne les modèles de probabilité de défaut (test de H1)", _not_implemented("6")),
    Step("baselines", "8", "Règle les seuils des stratégies de référence R2 et R3", _not_implemented("8")),
    Step("tune-ppo", "9", "Règle les hyperparamètres de PPO sur la validation", _not_implemented("9")),
    Step("train-ppo", "9", "Entraîne les agents PPO (multimodal, ou structuré = R4)", _not_implemented("9")),
    Step("train-dqn", "10", "Entraîne l'agent DQN (R5)", _not_implemented("10")),
    Step("evaluate", "11", "Évaluation appariée sur le test et tests statistiques", _not_implemented("11")),
    Step("sensitivity", "11", "Analyse de sensibilité aux poids et aux hypothèses", _not_implemented("11")),
    Step("report", "12", "Génère les tableaux et figures du chapitre 7", _not_implemented("12")),
)  # fmt: skip

STEPS: dict[str, Step] = {step.name: step for step in _STEPS}

# Ordre d'exécution de la commande « all » (synth est ajouté en tête si data.synthetic).
PIPELINE_ORDER: tuple[str, ...] = tuple(name for name in STEPS if name != "synth")


def register(name: str, func: StepFunc) -> None:
    """Remplace l'implémentation d'une étape existante."""
    step = STEPS[name]
    STEPS[name] = Step(step.name, step.phase, step.description, func)


def execute(name: str, cfg: dict[str, Any], **options: Any) -> StepResult:
    """Exécute une étape avec la graine de la configuration et écrit son manifeste.

    Une exception est convertie en résultat ``error`` (consigné dans le
    manifeste) plutôt que de remonter : la CLI décide alors de s'arrêter.
    """
    step = STEPS[name]
    set_global_seed(int(cfg.get("seed", 0)))
    try:
        result = step.func(cfg, **options)
    except Exception as exc:  # noqa: BLE001 - toute erreur d'étape doit être tracée
        result = StepResult(ERROR, message=f"{type(exc).__name__}: {exc}")
    write_manifest(
        step=name,
        cfg=cfg,
        out_dir=Paths.from_config(cfg).manifests,
        outputs=result.outputs,
        stats=result.stats,
        status=result.status,
        extra={"phase": step.phase, "options": options, "message": result.message},
    )
    return result


def pipeline_for(cfg: dict[str, Any]) -> list[str]:
    """Liste des étapes de la commande « all » pour cette configuration."""
    prefix = ["synth"] if cfg.get("data", {}).get("synthetic") else []
    return prefix + list(PIPELINE_ORDER)
