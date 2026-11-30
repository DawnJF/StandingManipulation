#!/usr/bin/env bash
# 无渲染因果评估：PICO 50 Hz 流式指令，WBC 500 Hz。
# 用法：./scripts/bench.sh [--duration 20] [--no-rl] [--out PATH]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"
command -v "$PY" >/dev/null 2>&1 || { echo "未找到 ${PY}，请先 conda activate g1wbc（或设置 PYTHON 指向解释器）" >&2; exit 1; }
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m g1_wbc.bench "$@"
