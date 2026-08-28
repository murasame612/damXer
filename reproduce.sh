#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

MODE="${1:-check}"
if [[ "$MODE" != --* ]]; then
  shift || true
else
  MODE="check"
fi

if [[ "$MODE" == "check" ]]; then
  exec python3 scripts/reproduce.py --mode check "$@"
fi

if [[ "$MODE" == "zero-lookahead" ]]; then
  ZERO_PYTHON="$(command -v python3.12 || true)"
  if [[ -z "$ZERO_PYTHON" ]] && command -v python3 >/dev/null 2>&1 && \
    python3 -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 12))'; then
    ZERO_PYTHON="$(command -v python3)"
  fi
  if [[ -z "$ZERO_PYTHON" ]]; then
    echo "Python 3.12 is required for the frozen zero-lookahead byte reproduction." >&2
    echo "Install Python 3.12, then rerun ./reproduce.sh zero-lookahead." >&2
    exit 2
  fi

  ZERO_ENV=.venv-zero-lookahead-py312
  if [[ -x "$ZERO_ENV/bin/python" ]] && ! "$ZERO_ENV/bin/python" -c \
    'import sys; raise SystemExit(sys.version_info[:2] != (3, 12))'; then
    echo "$ZERO_ENV exists but is not a Python 3.12 environment." >&2
    echo "Move that generated directory aside, then rerun this command." >&2
    exit 2
  fi
  if [[ ! -x "$ZERO_ENV/bin/python" ]]; then
    "$ZERO_PYTHON" -m venv "$ZERO_ENV"
    "$ZERO_ENV/bin/python" -m pip install --upgrade pip
    "$ZERO_ENV/bin/python" -m pip install -r requirements-zero-lookahead.txt
  fi
  zero_runtime_ok() {
    "$ZERO_ENV/bin/python" -c \
      'import numpy, pandas, scipy; assert (numpy.__version__, pandas.__version__, scipy.__version__) == ("2.4.4", "3.0.3", "1.17.1")' \
      >/dev/null 2>&1
  }
  if ! zero_runtime_ok; then
    "$ZERO_ENV/bin/python" -m pip install -r requirements-zero-lookahead.txt
  fi
  if ! zero_runtime_ok; then
    echo "Could not establish the frozen zero-lookahead numerical runtime." >&2
    echo "Inspect $ZERO_ENV, then rerun this command." >&2
    exit 2
  fi
  exec "$ZERO_ENV/bin/python" scripts/reproduce.py --mode zero-lookahead "$@"
fi

if [[ ! -x .venv/bin/python ]]; then
  PYTHON="$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)"
  "$PYTHON" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements-forecasting.txt
fi

exec .venv/bin/python scripts/reproduce.py --mode "$MODE" "$@"
