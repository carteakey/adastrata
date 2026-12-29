#!/usr/bin/env bash
# Fetch local tracking refs for PolyStrata and Strata without touching the
# working tree, serving configs, or GitHub branches, and report revisions
# against the pinned component baselines in tools/upstream-baselines.json.
set -euo pipefail

ROOT="$(cd -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASELINES="$ROOT/tools/upstream-baselines.json"
NO_FETCH=0
JSON_OUT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-fetch) NO_FETCH=1; shift ;;
    --json) JSON_OUT=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: tools/sync-upstream.sh [--no-fetch] [--json]

Fetches local remote-tracking refs for both upstreams (PolyStrata as
upstream/main, Strata as strata-upstream/main) and reports exact fetched
revisions against tools/upstream-baselines.json. Never modifies the working
tree, local branches, or GitHub branches.
EOF
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

cd "$ROOT"

ensure_remote() {
  local name="$1" url="$2"
  if ! git remote get-url "$name" >/dev/null 2>&1; then
    git remote add "$name" "$url"
  fi
}

if [[ "$NO_FETCH" -eq 0 ]]; then
  while IFS=$'\t' read -r remote url branch; do
    ensure_remote "$remote" "$url"
    git fetch --no-write-fetch-head --tags -q "$remote" "$branch"
  done < <(python3 -c '
import json, sys
data = json.load(open(sys.argv[1]))
for item in data["upstreams"].values():
    print(f"{item[\"remote\"]}\t{item[\"url\"]}\t{item[\"branch\"]}")
' "$BASELINES")
fi

python3 - "$ROOT" "$BASELINES" "$JSON_OUT" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
baselines = json.loads(Path(sys.argv[2]).read_text())
json_out = sys.argv[3] == "1"


def git(*args):
    p = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        return None
    return p.stdout.strip()


def commit_info(rev):
    out = git("log", "-1", "--format=%H%x1f%h%x1f%ad%x1f%s", "--date=short", rev)
    if not out:
        return None
    full, short, date, subject = out.split("\x1f", 3)
    return {"sha": full, "short": short, "date": date, "subject": subject}


report = {
    "head": commit_info("HEAD"),
    "branch": git("branch", "--show-current") or "detached",
    "upstreams": {},
}

for key, cfg in baselines["upstreams"].items():
    ref = cfg["ref"]
    base = cfg["baseline"]
    tip = commit_info(ref)
    base_info = commit_info(base)
    ahead = None
    if tip and base_info:
        cnt = git("rev-list", "--count", f"{base}..{ref}")
        ahead = int(cnt) if cnt is not None and cnt.isdigit() else None
    tags_raw = git("tag", "-l", cfg["tag_pattern"], "--sort=-v:refname") or ""
    tags = [t for t in tags_raw.splitlines() if t]
    if key == "strata":
        tags = [t for t in tags if "poly" not in t]
    report["upstreams"][key] = {
        "remote": cfg["remote"],
        "url": cfg["url"],
        "ref": ref,
        "components": cfg["components"],
        "baseline_label": cfg["baseline_label"],
        "baseline": base_info,
        "tip": tip,
        "commits_ahead": ahead,
        "latest_tags": tags[:5],
    }

if json_out:
    print(json.dumps(report, indent=2))
    sys.exit(0)

head = report["head"] or {}
print(f"adastrata HEAD: {head.get('short', '?')} ({report['branch']}, {head.get('date', '?')}) {head.get('subject', '')}")
print()
for key, item in report["upstreams"].items():
    base = item["baseline"] or {}
    tip = item["tip"] or {}
    comps = ", ".join(item["components"])
    tags = ", ".join(item["latest_tags"][:3]) or "(none)"
    print(f"[{key}] ref={item['ref']}  components={comps}")
    print(f"  baseline : {base.get('short', 'MISSING')} ({base.get('date', '?')}) — {item['baseline_label']}")
    if tip:
        print(f"  tip      : {tip['short']} ({tip['date']}) {tip['subject']}")
        print(f"  ahead    : {item['commits_ahead']} commits | latest tags: {tags}")
    else:
        print("  tip      : NOT FETCHED (run tools/sync-upstream.sh without --no-fetch)")
    print()
PY
