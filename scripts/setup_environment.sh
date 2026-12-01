#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
conda env create --prefix "$project_root/.venv-nav" --file environment.yml
conda run --prefix "$project_root/.venv-nav" python -m pip install -r requirements/navigation.txt
conda create -y --prefix "$project_root/.venv-visual" python=3.10 pip
conda run --prefix "$project_root/.venv-visual" python -m pip install -r requirements/visual.txt
conda create -y --prefix "$project_root/.venv-qwen" python=3.9 pip
conda run --prefix "$project_root/.venv-qwen" python -m pip install -r requirements/qwen.txt
mkdir -p .deps
git clone https://github.com/facebookresearch/habitat-lab.git .deps/habitat-lab
git -C .deps/habitat-lab checkout 51b94411b0755f33db53f8e72e34451d46492102
