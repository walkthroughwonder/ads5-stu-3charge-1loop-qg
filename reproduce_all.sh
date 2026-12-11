#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: python3 not found on PATH (set PYTHON_BIN if needed)." >&2
  exit 1
fi

MODE="${1:---verify-fast}"
case "$MODE" in
  --verify-fast)
    echo "=== Paper VI Fast Live Verification (5 Gates, Zero Mutation) ==="
    "$PYTHON_BIN" -u src/verify_all_paper6.py
    echo ""
    echo "=== SHA-256 Manifest Verification ==="
    shasum -a 256 -c MANIFEST_SHA256.txt
    echo "=== PAPER VI --verify-fast PASSED! ==="
    ;;
  --full)
    echo "=== Paper VI Full Regeneration (5 Gates + 300-DPI Figure + SHA-256) ==="
    "$PYTHON_BIN" -u src/verify_all_paper6.py --full
    echo ""
    echo "=== SHA-256 Manifest Verification ==="
    shasum -a 256 -c MANIFEST_SHA256.txt
    echo "=== PAPER VI --full PASSED! ==="
    ;;
  *)
    echo "Usage: bash reproduce_all.sh [--verify-fast | --full]" >&2
    exit 2
    ;;
esac
