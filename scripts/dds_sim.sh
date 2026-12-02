#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# macOS 的 MuJoCo 被动查看器要求主线程留给 Cocoa，必须用 mjpython 启动。
if [[ -z "${PYTHON:-}" && "$(uname -s)" == "Darwin" ]] && command -v mjpython >/dev/null 2>&1; then
  PYTHON=mjpython
fi
exec "${PYTHON:-python}" -m g1_wbc.deploy.sim "$@"
