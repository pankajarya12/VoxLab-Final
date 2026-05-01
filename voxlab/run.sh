#!/usr/bin/env bash
# One-command launcher for VoxLab
set -euo pipefail

cd "$(dirname "$0")"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
log()  { echo -e "${GREEN}[voxlab]${NC} $*"; }
warn() { echo -e "${YELLOW}[voxlab]${NC} $*"; }
err()  { echo -e "${RED}[voxlab]${NC} $*"; }

PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null || { err "python3 not found"; exit 1; }

if [ ! -d ".venv" ]; then
  log "Creating virtualenv .venv"
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

log "Installing Python dependencies"
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

log "Running dependency check"
python scripts/check_deps.py || warn "Some optional deps missing — continuing"

if [ ! -f "models/logreg.joblib" ]; then
  log "Training models (first run)"
  python scripts/train_model.py
fi

log "Launching Streamlit at http://localhost:8501"
exec streamlit run app.py
