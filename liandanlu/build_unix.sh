#!/usr/bin/env bash
# 炼丹炉 v1.0 打包（Ubuntu / macOS，在目标系统上运行）
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
"$PY" -m pip install --upgrade pyinstaller PySide6 numpy
rm -rf build dist
"$PY" -m PyInstaller --noconfirm liandanlu.spec
echo "包在 dist/Liandanlu/ ，启动： ./dist/Liandanlu/Liandanlu"
echo "自测： QT_QPA_PLATFORM=offscreen ./dist/Liandanlu/Liandanlu --selftest"
