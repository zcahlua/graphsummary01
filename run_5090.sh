#!/usr/bin/env bash
# 仅在明确传入动作时执行。保留调度器原有 GPU 掩码，绝不自动选多张卡。
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ -n "${PYTHON_BIN:-}" ]]; then
  py="$PYTHON_BIN"
elif [[ -x .venv/bin/python ]]; then
  py=.venv/bin/python
else
  py=python3
fi
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "$py" -B run.py "$@"
