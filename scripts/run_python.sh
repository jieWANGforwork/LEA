#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/utilities${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python3}" "$@"
