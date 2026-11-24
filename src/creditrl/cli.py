"""Interface en ligne de commande ``creditrl``.

Une commande par étape du pipeline, plus ``all`` (chaîne complète),
``synth`` (données de test) et ``info`` (configuration résolue). Toutes les
commandes acceptent ``--config`` et des surcharges répétables
``--set cle.sous_cle=valeur``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from creditrl import __version__
from creditrl.pipeline import NOT_IMPLEMENTED, OK, PIPELINE_ORDER, STEPS, StepResult, execute, pipeline_for
from creditrl.utils.config import ConfigError, load_config
from creditrl.utils.lock import PipelineLockedError, pipeline_lock
from creditrl.utils.paths import Paths

app = typer.Typer(
    help="Risque de crédit multimodal : Frozen LLM + Deep Reinforcement Learning.",
    no_args_is_help=True,
    add_completion=False,
)

DEFAULT_CONFIG = Path("configs/default.yaml")
ConfigOption = Annotated[
    Path, typer.Option("--config", "-c", help="Fichier de configuration YAML.", dir_okay=False)
]
SetOption = Annotated[
    list[str] | None,
    typer.Option("--set", help="Surcharge cle.sous_cle=valeur (répétable)."),
]


def _load(config: Path, overrides: list[str] | None) -> dict[str, Any]:
    try:
        return load_config(config, overrides or [])
    except ConfigError as exc:
        typer.secho(f"Erreur de configuration : {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc


def _print_result(name: str, result: StepResult) -> None:
    if result.status == OK:
        label, color = "ok", typer.colors.GREEN
    elif result.status == NOT_IMPLEMENTED:
        label, color = "à faire", typer.colors.YELLOW
    else:
        label, color = result.status, typer.colors.RED
    detail = f" ({result.message})" if result.message else ""
    typer.echo(f"  {name:<12} " + typer.style(f"[{label}]", fg=color) + detail)


LOCKED_EXIT_CODE = 3


@contextmanager
def _locked(cfg: dict[str, Any], command: str) -> Iterator[None]:
    """Verrou d'exécution sur les dossiers de la configuration ; code de sortie 3 s'il est pris."""
    try:
        with pipeline_lock(Paths.from_config(cfg).artifacts, command=command):
            yield
    except PipelineLockedError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(LOCKED_EXIT_CODE) from exc


def _run(name: str, config: Path, overrides: list[str] | None, **options: Any) -> None:
    cfg = _load(config, overrides)
    with _locked(cfg, f"creditrl {name}"):
        result = execute(name, cfg, **options)
    _print_result(name, result)
    if result.status not in (OK, NOT_IMPLEMENTED):
        raise typer.Exit(1)


def _make_command(name: str):
    def command(config: ConfigOption = DEFAULT_CONFIG, overrides: SetOption = None) -> None:
        _run(name, config, overrides)

    command.__doc__ = STEPS[name].description
    return command


for _name in ("synth", *PIPELINE_ORDER):
    if _name != "train-ppo":
        app.command(_name)(_make_command(_name))


@app.command("train-ppo")
def train_ppo(
    config: ConfigOption = DEFAULT_CONFIG,
    overrides: SetOption = None,
    structured_only: Annotated[
        bool,
        typer.Option("--structured-only", help="Retire le bloc textuel de l'état (stratégie R4)."),
    ] = False,
) -> None:
    """Entraîne les agents PPO (multimodal, ou structuré = R4)."""
    _run("train-ppo", config, overrides, structured_only=structured_only)


@app.command("all")
def run_all(config: ConfigOption = DEFAULT_CONFIG, overrides: SetOption = None) -> None:
    """Enchaîne toutes les étapes du pipeline."""
    cfg = _load(config, overrides)
    with _locked(cfg, "creditrl all"):  # un seul verrou pour toute la chaîne
        typer.echo(f"Pipeline complet — {cfg['_source']}")
        for name in pipeline_for(cfg):
            result = execute(name, cfg)
            _print_result(name, result)
            if result.status not in (OK, NOT_IMPLEMENTED):
                typer.secho("Arrêt du pipeline : les étapes suivantes dépendent de celle-ci.", fg=typer.colors.RED, err=True)
                raise typer.Exit(1)


@app.command("info")
def info(config: ConfigOption = DEFAULT_CONFIG, overrides: SetOption = None) -> None:
    """Affiche la configuration résolue (héritage et surcharges appliqués)."""
    cfg = _load(config, overrides)
    typer.echo(f"# creditrl {__version__}")
    typer.echo(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), nl=False)


if __name__ == "__main__":
    app()
