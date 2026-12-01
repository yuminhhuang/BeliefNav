#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
if [[ -f .env.local ]]; then
  set -a
  source .env.local
  set +a
fi
export PYTHONPATH="$project_root/.deps/habitat-lab:$project_root"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export MAGNUM_LOG=quiet GLOG_minloglevel=2
exec "${NAV_PYTHON:-$project_root/.venv-nav/bin/python}" -m beliefnav.web "$@"
