# creditrl — risque de crédit multimodal (Frozen LLM + DRL)

Code du mémoire *Modélisation dynamique du risque de crédit par approche
multimodale : synergie entre les Large Language Models et le Deep
Reinforcement Learning*. Le plan complet se trouve dans
`../PLAN_IMPLEMENTATION.md`.

## Installation

Python 3.12 et [uv](https://docs.astral.sh/uv/). L'environnement virtuel est
créé **hors du dépôt**, dans `~/.venvs/` (voir l'encadré macOS ci-dessous) :

```bash
uv venv --python 3.12 ~/.venvs/credit-llm-drl
source ~/.venvs/credit-llm-drl/bin/activate
uv pip install -e '.[dev]'           # socle + tests (Phase 0)
uv pip install -e '.[all]'           # tout : scoring, LLM, RL, API
```

Sous Linux/WSL, `torch` est installé depuis l'index PyTorch **CUDA 12.8**
(voir `[tool.uv.sources]` dans `pyproject.toml`) : c'est obligatoire pour la
RTX 5080 (architecture Blackwell). Vérification :

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

> **macOS avec iCloud Drive (dossier `Documents` synchronisé).** iCloud
> marque « hidden » tous les fichiers d'un dossier caché comme `.venv/`, et
> Python ≥ 3.12 ignore les fichiers `.pth` cachés. L'installation éditable
> cesse alors de fonctionner (`ModuleNotFoundError: No module named
> 'creditrl'`), même après un `chflags nohidden`, car la synchronisation
> remet l'attribut. D'où l'environnement placé dans `~/.venvs/`, hors
> d'iCloud. Le problème ne se pose pas sous WSL/Linux.
>
> Pour la même raison, ne placez pas les **données réelles** (`data/`, des
> dizaines de Go) ni les modèles dans un dossier synchronisé : iCloud
> tenterait de tout téléverser.

## Utilisation

Une commande par étape du pipeline ; chaque étape lit les artefacts de la
précédente et écrit un manifeste JSON dans `<artifacts>/manifests/`.

```bash
creditrl --help                              # liste des commandes
creditrl info -c configs/smoke.yaml          # configuration résolue
creditrl all  -c configs/smoke.yaml          # chaîne complète sur données synthétiques
creditrl prepare -c configs/default.yaml     # une étape, données réelles
creditrl train-ppo --structured-only         # agent R4 (sans le bloc textuel)
creditrl all -c configs/smoke.yaml --set data.loans_per_year=50   # surcharge
```

| Commande | Phase | Rôle |
|---|---|---|
| `synth` | 0 | Données synthétiques de test (refusée si `data.synthetic` est faux) |
| `prepare` | 1 | Freddie Mac : panel mensuel, issues, découpage |
| `beigebook` | 2 | Collecte et découpage du Beige Book |
| `text` | 3 | Embeddings, extraction et quantification des signaux |
| `features` | 5 | Table multimodale prêt × mois |
| `pd` | 6 | Modèles de probabilité de défaut (H1) |
| `baselines` | 8 | Seuils des règles R2 et R3 |
| `tune-ppo`, `train-ppo` | 9 | Réglage et entraînement de PPO |
| `train-dqn` | 10 | Agent DQN (R5) |
| `evaluate`, `sensitivity` | 11 | Évaluation appariée, sensibilité |
| `report` | 12 | Tableaux et figures du chapitre 7 |

Les étapes pas encore développées sont marquées « à faire » et écrivent un
manifeste de statut `not_implemented` : la chaîne tourne de bout en bout dès
la Phase 0.

## Configurations

- `configs/default.yaml` : données réelles, valeurs du mémoire.
- `configs/smoke.yaml` : hérite de `default.yaml` (`inherits:`), données
  synthétiques, budgets réduits, **dossiers séparés** (`data/smoke/`,
  `artifacts/smoke/`). Aucun résultat du mémoire ne doit en provenir.

## Données

Non versionnées (`data/`, `artifacts/` sont dans `.gitignore`).

- Freddie Mac *Single-Family Loan-Level Dataset*, fichiers échantillons
  2005–2011 → `data/raw/freddie/sample_orig_<année>.txt` et
  `sample_svcg_<année>.txt`. ⚠️ Vérifier les positions des champs dans
  `src/creditrl/data/layout.py` avec le guide de la version téléchargée.
- Beige Book 2004–2015 : collecte automatique (Phase 2) ; les rapports
  manquants se déposent dans `data/raw/beigebook_manual/` au format
  `AAAA-MM-JJ_DD.txt` (date de publication, district sur 2 chiffres).

## Tests

```bash
pytest
```

## Organisation

```
configs/        default.yaml, smoke.yaml
src/creditrl/
  data/         layout Freddie Mac, districts, Beige Book, données synthétiques
  llm/ fusion/ scoring/ env/ agents/ evaluation/ api/   (phases suivantes)
  utils/        configuration, manifestes, mois, chemins, graines, empreintes
  pipeline.py   registre des étapes
  cli.py        commande creditrl
tests/
frontend/       application web React (Phase 13)
```
