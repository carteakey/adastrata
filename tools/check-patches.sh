#!/usr/bin/env bash
# Check fork patch coverage on HEAD and flag possible upstream replacements
# for manual verification.
set -euo pipefail
ROOT="$(cd -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 "$ROOT/tools/check_patches.py" "$@"
