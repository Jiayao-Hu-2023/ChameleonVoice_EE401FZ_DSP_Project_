#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -x .venv-mac/bin/python ]]; then
  python3 -m venv .venv-mac
fi

if ! .venv-mac/bin/python -c "import fastapi, numpy, scipy, sounddevice, uvicorn" >/dev/null 2>&1; then
  .venv-mac/bin/python -m pip install -r requirements.txt
fi

exec .venv-mac/bin/python -m backend.main
