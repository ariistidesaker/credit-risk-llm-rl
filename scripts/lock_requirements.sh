#!/usr/bin/env bash
# Régénère requirements.txt : versions EXACTES de toutes les dépendances
# (socle + scoring, LLM, RL, API, tests), valables à la fois sous macOS et
# sous Linux/WSL (résolution universelle).
#
# À relancer après toute modification des dépendances de pyproject.toml,
# puis commiter requirements.txt : c'est la liste citée en annexe C.
set -euo pipefail
cd "$(dirname "$0")/.."

uv pip compile pyproject.toml --all-extras --universal --python-version 3.12 \
    --emit-index-url -o requirements.txt

# torch CUDA 12.8 (Linux/WSL, RTX 5080) vient de l'index PyTorch, que uv
# n'inscrit pas de lui-même (index réservé à torch dans pyproject.toml).
sed -i.bak '/^--index-url /a\
--extra-index-url https://download.pytorch.org/whl/cu128
' requirements.txt && rm requirements.txt.bak

echo "requirements.txt : $(grep -c '==' requirements.txt) paquets figés"
