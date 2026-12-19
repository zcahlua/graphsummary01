#!/usr/bin/env bash
# 手动调用才创建环境和下载依赖。不会运行自测、预处理、训练或修改驱动。
set -euo pipefail
cd -- "$(dirname -- "$0")"
python_bin="${PYTHON:-python3.11}"
if [[ -e .venv ]]; then
  echo "已有 .venv，保留原环境。请按 README 手动核查或继续安装。" >&2
  exit 1
fi
"$python_bin" -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -r requirements-cu128.txt
.venv/bin/python -m pip check
echo "环境已建好。使用 source .venv/bin/activate 激活。"
