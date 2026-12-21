#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -d .venv ]]; then python3 -m venv .venv; fi
if [[ ! -f .venv/.installed ]]; then .venv/bin/python -m pip install -r requirements.txt; touch .venv/.installed; fi
if [[ ! -f frontend/dist/index.html ]]; then (cd frontend && npm ci && npm run build); fi
if [[ ! -f artifacts/model.joblib ]]; then .venv/bin/python -m insuralens.train; fi
echo 'Open http://127.0.0.1:8000'
exec .venv/bin/python -m insuralens.launch
