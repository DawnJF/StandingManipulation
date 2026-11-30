#!/usr/bin/env bash
# 打开 MuJoCo 交互窗口，因果地实时跟踪指令流。
# 用法：./scripts/viz.sh                 # PICO 50 Hz 录制
#       ./scripts/viz.sh wave --loop     # 内置关键帧场景 wave
#       ./scripts/viz.sh --stream pico --no-viewer
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"
command -v "$PY" >/dev/null 2>&1 || { echo "未找到 ${PY}，请先 conda activate g1wbc（或设置 PYTHON 指向解释器）" >&2; exit 1; }
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

# 省略 --stream 时：第一个参数不是 - 开头 -> 关键帧场景；否则 PICO。
if [[ $# -gt 0 && "${1:0:1}" != "-" ]]; then
  set -- --stream keyframes --scenario "$@"
elif [[ $# -eq 0 ]]; then
  set -- --stream pico
fi

exec "$PY" -m g1_wbc.live "$@"
