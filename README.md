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

# Linux / WSL (machine GPU) : versions exactes, torch CUDA 12.8
uv pip install -r requirements.txt
# macOS : même liste, sans l'index CUDA (inutile, et interrogé pour chaque paquet)
brew install libomp                  # OpenMP, requis par XGBoost sur macOS
grep -v '^--extra-index-url' requirements.txt > /tmp/requirements-macos.txt
uv pip install -r /tmp/requirements-macos.txt   # connexion lente : UV_HTTP_TIMEOUT=600

uv pip install -e . --no-deps        # le projet lui-même, en mode éditable
```

`requirements.txt` fige les **versions exactes** de toutes les dépendances
(liste de l'annexe C), pour macOS et Linux à la fois. Il se régénère avec
`./scripts/lock_requirements.sh` après toute modification des dépendances de
`pyproject.toml`. PyTorch est fixé à 2.11 sur toutes les machines : dernière
version publiée pour CUDA 12.8, et version attendue par TorchRL 0.15.

Installation partielle possible, sans versions figées : `uv pip install -e '.[dev]'`
(socle et tests seulement).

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

## Phase 3 sur la machine GPU (WSL + RTX 5080)

L'étape `text` utilise BGE-M3, Qwen3-Embedding-0.6B (comparaison) et
Qwen3-4B-Instruct-2507, tous gelés. Sur macOS, seule la configuration
`smoke` (substituts sans modèle) est prévue.

```bash
uv pip install -e '.[llm]'              # torch CUDA 12.8, transformers, sentence-transformers
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 1. Mesurer d'abord la vitesse et la qualité sur une seule année :
creditrl text --set 'text.beigebook_years=[2008, 2008]'   # ⚠️ voir la note ci-dessous
# 2. Puis tout le corpus (les segments déjà traités sont en cache) :
creditrl text
```

Note : `text.beigebook_years` ne filtre pas `beigebook.jsonl` ; pour un essai
partiel, relancer d'abord `creditrl beigebook` avec la même surcharge (tout
vient du cache HTML, sans réseau).

À vérifier dans `artifacts/manifests/manifest_text.json` après l'essai :
`share_valid_first_try` (JSON valide du premier coup), `share_failed`
(> 5 % : revoir la consigne ou `max_new_tokens`), `share_rejected_fidelity`
(passages inventés), `generator_revision` (version exacte du modèle).

Toute modification de la consigne (`src/creditrl/llm/schema.py`) doit
s'accompagner d'un changement de `PROMPT_VERSION` : un nouveau cache
d'extraction est alors créé, l'ancien reste disponible.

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
