#!/usr/bin/env bash
# Assemble the Docker build context for the final contest image (zhixun-rsi:a6-b7-c-supported).
#   contest/build_context.sh <解压后的 SDK 目录 contest-harness-sdk-1.0.4> [输出目录，默认 contest/build]
# 然后：docker build -t zhixun-rsi:a6-b7-c-supported contest/build && docker save zhixun-rsi:a6-b7-c-supported -o A6-B7-C-supported.tar
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SDK=${1:?usage: build_context.sh <sdk dir> [out dir]}
OUT=${2:-$HERE/build}
[ -f "$SDK/pyproject.toml" ] && [ -d "$SDK/contest_harness" ] && [ -f "$SDK/template/harness.py" ] || { echo "不是 SDK 目录: $SDK" >&2; exit 2; }
rm -rf "$OUT"
mkdir -p "$OUT/sdk" "$OUT/app"
cp "$SDK/pyproject.toml" "$OUT/sdk/"
[ -f "$SDK/README.md" ] && cp "$SDK/README.md" "$OUT/sdk/"
cp -r "$SDK/contest_harness" "$OUT/sdk/contest_harness"
cp -r "$HERE/app_final/." "$OUT/app/"
cp "$SDK/template/harness.py" "$OUT/app/harness.py"
cp "$SDK/template/harness.py" "$OUT/app/image6/harness.py"
cp "$SDK/template/harness.py" "$OUT/app/current_c/harness.py"
cp "$HERE/Dockerfile" "$OUT/Dockerfile"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
echo "build context: $OUT ($(du -sh "$OUT" | cut -f1))"
