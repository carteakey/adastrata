#!/usr/bin/env python3
"""Compare PolyStrata and Strata upstream refs against pinned component baselines.

Filters out non-Ada / non-Linux noise (Metal, SYCL, ROCm, Blackwell-only,
Windows-only, desktop app, translations) and ranks candidate commits for
RTX 4070 12 GB (sm_89, Linux x86-64, 64 GB DDR5, AVX2/AVX-VNNI).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES_PATH = ROOT / "tools/upstream-baselines.json"

NOISE_PATH_PREFIXES = (
    "engine/metal/",
    "engine/sycl/",
    "engine/src/kernels/metal/",
    "engine/src/kernels/sycl/",
    "engine/src/kernels/rocm/",
    "engine/include/strata/cuda/sm120/",
    "app/",
    "docs/benchmarks/",
    ".github/",
)

NOISE_SUBJECT_RE = re.compile(
    r"\b("
    r"metal|apple\d*|macos|darwin|sycl|xpu|intel arc|rocm|hip|gfx1\d+|radeon|strix halo|amd|"
    r"sm_?120|blackwell|nvfp4|dgx spark|win32|windows|wddm|msvc|avx-?512|multi-?gpu|layer[- ]split|"
    r"readme\.[a-z]{2}|localization|i18n|lingo"
    r")\b",
    re.IGNORECASE,
)

NOISE_FILE_RE = re.compile(
    r"(^README\.[a-zA-Z-]+\.md$|\.bat$|Dockerfile\.rocm$|metal|sycl|rocm|hip|sm120|avx512|win32|wddm|multigpu)",
    re.IGNORECASE,
)

HIGH_SIGNAL_PATHS = {
    "polystrata": (
        ("engine/src/poly/", 4, "poly"),
        ("engine/src/kernels/cuda/", 4, "cuda"),
        ("engine/src/core/", 3, "core"),
        ("engine/src/spec/", 3, "spec"),
        ("engine/src/program/generate.cpp", 3, "probe/cli"),
        ("engine/include/strata/artifact/gguf_reader", 3, "gguf"),
        ("terminal/serve/", 2, "serve"),
    ),
    "strata": (
        ("engine/src/nemochonk/ncx/", 5, "ncx"),
        ("engine/src/nemochonk/", 4, "nemochonk"),
        ("engine/src/kernels/cuda/", 4, "cuda"),
        ("engine/src/core/", 3, "core"),
        ("engine/src/spec/", 3, "spec"),
        ("engine/src/program/generate.cpp", 3, "probe/cli"),
        ("engine/include/strata/artifact/gguf_reader", 3, "gguf"),
        ("terminal/serve/", 2, "serve"),
    ),
}

BOOST_KEYWORDS: tuple[tuple[re.Pattern[str], int, str], ...] = (
    (re.compile(r"\b(sm_?89|ada|4070|4090|rtx 40)\b", re.I), 4, "ada"),
    (re.compile(r"\b(pcie|aspm|probe|h2d|pinned|vram|reserve|budget|oom|evict)\b", re.I), 3, "mem/pcie"),
    (re.compile(r"\b(expert|cache|swap|slot|lru|prefill|chunk|decode)\b", re.I), 2, "moe/perf"),
    (re.compile(r"\b(dflash|dmtp|mtp|draft|spec|block_guess|own_blocks)\b", re.I), 3, "draft"),
    (re.compile(r"\b(vision|image|pixtral|img_super|cancel|stop|borrow)\b", re.I), 3, "vision"),
    (re.compile(r"\b(iq3|iq2|mmvq|avx2|vnni|k8v4|kv[-_ ]grow|ple)\b", re.I), 2, "quant/kv"),
    (re.compile(r"\b(fix|bug|crash|hang|leak|race|nan|inf|correctness|kld|divergence)\b", re.I), 2, "fix"),
)

ENV_VAR_RE = re.compile(r"\b(?:STRATA|NCX)_[A-Z0-9_]{2,}\b")
ENV_NOISE_RE = re.compile(
    r"(SM120|GFX\d|RDNA|HIP_|METAL|SYCL|INTEL|WIN8G|WDDM|PEER_|ARM_|NEON|AVX512|HAVE_|HAS_|NOINLINE|TOPO_)",
    re.IGNORECASE,
)


def filter_env_switches(names: set[str]) -> list[str]:
    """Keep runtime-relevant Ada/Linux STRATA_*/NCX_* env vars."""
    return sorted(n for n in names if ENV_VAR_RE.fullmatch(n) and not ENV_NOISE_RE.search(n))


def _git(root: Path, *args: str) -> str:
    p = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip() or f"git {' '.join(args)} failed")
    return p.stdout


def classify_commit(
    source: str,
    sha: str,
    date: str,
    subject: str,
    files: list[str],
) -> dict[str, object]:
    """Score a commit for RTX 4070 sm_89 Linux relevance."""
    relevant_files = [
        f
        for f in files
        if not f.startswith(NOISE_PATH_PREFIXES) and not NOISE_FILE_RE.search(f)
    ]

    if files and not relevant_files:
        return {
            "sha": sha,
            "date": date,
            "subject": subject,
            "score": -10,
            "noise": True,
            "reason": "non-ada/non-linux paths only",
            "areas": [],
            "files": files[:5],
        }

    path_rules = HIGH_SIGNAL_PATHS.get(source, ())
    score = 0
    areas: list[str] = []
    matched_paths = 0
    for f in relevant_files:
        for prefix, weight, area in path_rules:
            if f.startswith(prefix):
                matched_paths += 1
                if area not in areas:
                    areas.append(area)
                    score += weight
                break

    if matched_paths == 0:
        return {
            "sha": sha,
            "date": date,
            "subject": subject,
            "score": 0,
            "noise": True,
            "reason": "outside engine/serve paths",
            "areas": [],
            "files": files[:5],
        }

    if NOISE_SUBJECT_RE.search(subject) and not re.search(r"\b(cuda|sm_?89|ada|ncx|poly|inkling)\b", subject, re.I):
        return {
            "sha": sha,
            "date": date,
            "subject": subject,
            "score": -5,
            "noise": True,
            "reason": "non-ada platform subject",
            "areas": areas,
            "files": relevant_files[:5],
        }

    tags: list[str] = []
    for pattern, weight, tag in BOOST_KEYWORDS:
        if pattern.search(subject):
            score += weight
            tags.append(tag)

    return {
        "sha": sha,
        "date": date,
        "subject": subject,
        "score": score,
        "noise": False,
        "areas": areas,
        "tags": tags,
        "files": relevant_files[:6],
    }


def parse_git_log(raw: str) -> list[tuple[str, str, str, list[str]]]:
    """Parse git log --no-merges --name-only with custom record delimiter."""
    entries: list[tuple[str, str, str, list[str]]] = []
    for block in raw.split("\x1e"):
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        header = lines[0].split("\x1f", 2)
        if len(header) != 3:
            continue
        sha, date, subject = header
        files = [ln.strip() for ln in lines[1:] if ln.strip()]
        entries.append((sha, date, subject, files))
    return entries


def extract_new_env_switches(root: Path, base: str, ref: str, paths: list[str]) -> list[str]:
    """Return runtime STRATA_*/NCX_* env switches present in ref but not in base under paths."""
    def collect(rev: str) -> set[str]:
        p = subprocess.run(
            ["git", "-C", str(root), "grep", "-h", "-E", r'getenv\s*\(\s*"(STRATA|NCX)_|"(STRATA|NCX)_[A-Z0-9_]{2,}"', rev, "--", *paths],
            capture_output=True,
            text=True,
        )
        if p.returncode not in (0, 1):
            raise RuntimeError(p.stderr.strip() or f"git grep failed for {rev}")
        found: set[str] = set()
        for ln in p.stdout.splitlines():
            for match in re.findall(r'"((?:STRATA|NCX)_[A-Z0-9_]{2,})"', ln):
                found.add(match)
        return found

    old_vars = collect(base)
    new_vars = collect(ref)
    return filter_env_switches(new_vars - old_vars)


def audit_source(
    root: Path,
    source: str,
    cfg: dict[str, object],
    since_override: str | None = None,
    limit: int = 25,
    include_env: bool = True,
) -> dict[str, object]:
    base = since_override or str(cfg["baseline"])
    ref = str(cfg["ref"])

    if since_override and since_override.startswith("v") and "/" not in since_override:
        tag = f"refs/adastrata/releases/{cfg['remote']}/{since_override}"
        base = _git(root, "rev-parse", "--verify", tag + "^{commit}").strip()

    raw = _git(
        root,
        "log",
        "--no-merges",
        "--date=short",
        "--format=%x1e%h%x1f%ad%x1f%s",
        "--name-only",
        f"{base}..{ref}",
    )
    parsed = parse_git_log(raw)
    scored = [classify_commit(source, sha, date, subj, files) for sha, date, subj, files in parsed]
    relevant = [c for c in scored if not c["noise"]]
    # Sort descending by score, then descending by date
    relevant.sort(key=lambda c: (int(c["score"]), str(c["date"])), reverse=True)

    env_paths = (
        ["engine/src/poly", "engine/src/core", "engine/src/kernels/cuda", "engine/src/program"]
        if source == "polystrata"
        else ["engine/src/nemochonk/ncx", "engine/src/core", "engine/src/kernels/cuda", "engine/src/program"]
    )
    new_env = extract_new_env_switches(root, base, ref, env_paths) if include_env else []

    tip_short = _git(root, "rev-parse", "--short=9", ref).strip()
    base_short = _git(root, "rev-parse", "--short=9", base).strip()

    return {
        "source": source,
        "ref": ref,
        "components": cfg["components"],
        "baseline": base_short,
        "baseline_label": since_override or cfg["baseline_label"],
        "tip": tip_short,
        "total_non_merge_commits": len(parsed),
        "relevant_count": len(relevant),
        "filtered_noise_count": len(parsed) - len(relevant),
        "top_candidates": relevant[:limit],
        "new_env_switches": new_env,
    }


def format_markdown(results: list[dict[str, object]]) -> str:
    lines: list[str] = ["# adastrata Upstream Audit", ""]
    for res in results:
        comps = ", ".join(res["components"])
        lines.append(
            f"## {res['source']} (`{res['ref']}`, components: {comps})"
        )
        lines.append(
            f"- Range: `{res['baseline']}` ({res['baseline_label']}) .. `{res['tip']}`"
        )
        lines.append(
            f"- Non-merge commits: {res['total_non_merge_commits']} total | "
            f"**{res['relevant_count']} relevant** | {res['filtered_noise_count']} filtered as non-Ada/non-engine noise"
        )
        lines.append("")
        cands = res["top_candidates"]
        if cands:
            lines.append("| Score | Date | Commit | Areas | Subject |")
            lines.append("|---:|---|---|---|---|")
            for c in cands:
                areas = ", ".join(c["areas"])
                subj = str(c["subject"]).replace("|", r"\|")
                lines.append(
                    f"| {c['score']} | {c['date']} | `{c['sha']}` | {areas} | {subj} |"
                )
        else:
            lines.append("_No relevant commits in range._")
        lines.append("")
        switches = res["new_env_switches"]
        lines.append(f"### New `STRATA_*` / `NCX_*` switches ({len(switches)})")
        if switches:
            lines.append(", ".join(f"`{s}`" for s in switches[:40]))
            if len(switches) > 40:
                lines.append(f"_(+{len(switches) - 40} more; run with `--json` for full list)_")
        else:
            lines.append("_None._")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=["all", "polystrata", "strata"],
        default="all",
        help="Which upstream tracking ref to audit",
    )
    parser.add_argument("--since", help="Override baseline commit/tag (requires single --source)")
    parser.add_argument("--limit", type=int, default=20, help="Max ranked commits per upstream")
    parser.add_argument("--no-env", action="store_true", help="Skip env switch diff scan")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args(argv)

    if args.since and args.source == "all":
        parser.error("--since requires --source polystrata or --source strata")

    data = json.loads(BASELINES_PATH.read_text())
    sources = list(data["upstreams"].keys()) if args.source == "all" else [args.source]

    results = [
        audit_source(
            ROOT,
            src,
            data["upstreams"][src],
            since_override=args.since,
            limit=args.limit,
            include_env=not args.no_env,
        )
        for src in sources
    ]

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(format_markdown(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
