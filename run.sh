#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "已生成 .env；请填写当前提供商的 API 密钥。见 README。"
  exit 0
fi
if [[ ! -x .venv/bin/python ]]; then
  python_bin="$(command -v python3.12 || command -v python3 || true)"
  if [[ -z "$python_bin" ]]; then
    echo "未找到 Python；请先安装 Python 3.12。" >&2
    exit 1
  fi
  "$python_bin" -m venv .venv
  .venv/bin/python -m pip install -r requirements-local.txt
fi
exec .venv/bin/python -m streamlit run app.py --server.headless=true
