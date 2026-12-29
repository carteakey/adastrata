#!/usr/bin/env bash
# Compare PolyStrata and Strata upstream tracking refs against pinned baselines
# and rank RTX 4070 (sm_89) candidate changes for review.
set -euo pipefail
ROOT="$(cd -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 "$ROOT/tools/audit_upstream.py" "$@"
