#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-"$SCRIPT_DIR/.build"}"
STOCKFISH_REF="${STOCKFISH_REF:-master}"
ARCH="${ARCH:-x86-64}"
JOBS="${JOBS:-2}"
UPSTREAM="https://github.com/official-stockfish/Stockfish.git"

command -v git >/dev/null 2>&1 || { echo "ERROR: git is required." >&2; exit 1; }
command -v make >/dev/null 2>&1 || { echo "ERROR: GNU make is required." >&2; exit 1; }
command -v c++ >/dev/null 2>&1 || { echo "ERROR: a C++ compiler is required." >&2; exit 1; }

mkdir -p "$BUILD_DIR"
SOURCE_DIR="$BUILD_DIR/Stockfish"

if [[ -d "$SOURCE_DIR/.git" ]]; then
  git -C "$SOURCE_DIR" fetch --depth 1 origin "$STOCKFISH_REF"
  git -C "$SOURCE_DIR" checkout --detach FETCH_HEAD
else
  git clone --depth 1 --branch "$STOCKFISH_REF" "$UPSTREAM" "$SOURCE_DIR"
fi

REVISION="$(git -C "$SOURCE_DIR" rev-parse HEAD)"
echo "CCE upstream: $UPSTREAM"
echo "CCE Stockfish revision: $REVISION"
echo "CCE architecture: $ARCH"
echo "CCE build jobs: $JOBS"

make -C "$SOURCE_DIR/src" -j"$JOBS" build ARCH="$ARCH"

mkdir -p "$SCRIPT_DIR/dist"
install -m 0755 "$SOURCE_DIR/src/stockfish" "$SCRIPT_DIR/dist/stockfish"
printf '%s\n' "$REVISION" > "$SCRIPT_DIR/dist/STOCKFISH_REVISION"

echo "Build complete: $SCRIPT_DIR/dist/stockfish"
"$SCRIPT_DIR/dist/stockfish" <<< $'uci\nquit'
