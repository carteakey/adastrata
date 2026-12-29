#!/usr/bin/env python3
"""Check fork patch coverage on HEAD and scan fetched upstreams for possible replacements.

Grep/blob matches in upstream are review hints only: every patch retirement
still requires a clean upstream build + boot/functional check per docs/ADA_FIXES.md.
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


def _git_show(root: Path, rev: str, rel_path: str) -> str | None:
    p = subprocess.run(
        ["git", "-C", str(root), "show", f"{rev}:{rel_path}"],
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        return None
    return p.stdout


def _git_exists(root: Path, rev: str, rel_path: str) -> bool:
    p = subprocess.run(
        ["git", "-C", str(root), "cat-file", "-e", f"{rev}:{rel_path}"],
        capture_output=True,
        text=True,
    )
    return p.returncode == 0


def _git_ref_ok(root: Path, rev: str) -> bool:
    p = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--verify", "--quiet", rev],
        capture_output=True,
        text=True,
    )
    return p.returncode == 0


def evaluate_patch(
    name: str,
    target: str,
    local_checks: list[tuple[str, bool]],
    upstream_ref: str,
    upstream_available: bool,
    upstream_hint: tuple[str, str],
) -> dict[str, object]:
    missing = [label for label, ok in local_checks if not ok]
    status = "present" if not missing else "MISSING"
    hint_status, hint_detail = upstream_hint if upstream_available else ("unfetched", f"{upstream_ref} not fetched")
    return {
        "patch": name,
        "target": target,
        "local_status": status,
        "missing_markers": missing,
        "upstream_ref": upstream_ref,
        "upstream_status": hint_status,
        "upstream_detail": hint_detail,
    }


def _check_ple_split_in_blob(blob: str | None) -> tuple[bool, bool]:
    """Return (has_table_only_helper, consulted_in_validate_split)."""
    if not blob:
        return (False, False)
    has_helper = "ple_gguf_table_only" in blob or "per_layer_token_embd.weight" in blob
    # Extract validate_split body conservatively
    m = re.search(r"validate_split\s*\([^)]*\)[^{]*\{", blob)
    if not m:
        return (has_helper, False)
    snippet = blob[m.start() : m.start() + 3500]
    in_validate = (
        "per_layer_token_embd.weight" in snippet
        or "ple_gguf_table_only" in snippet
    )
    return (has_helper, in_validate)


def run_checks(root: Path, head: str = "HEAD") -> list[dict[str, object]]:
    baselines = json.loads((root / "tools/upstream-baselines.json").read_text())
    poly_ref = baselines["upstreams"]["polystrata"]["ref"]
    strata_ref = baselines["upstreams"]["strata"]["ref"]
    poly_ok = _git_ref_ok(root, poly_ref)
    strata_ok = _git_ref_ok(root, strata_ref)

    results: list[dict[str, object]] = []

    # 1. External Q8_0 PLE shard exemption (gguf_reader.hpp + native_dense.cpp)
    gguf_local = _git_show(root, head, "engine/include/strata/artifact/gguf_reader.hpp") or ""
    dense_local = _git_show(root, head, "engine/src/core/native_dense.cpp") or ""
    _, local_ple_split = _check_ple_split_in_blob(gguf_local)
    gguf_strata = _git_show(root, strata_ref, "engine/include/strata/artifact/gguf_reader.hpp") if strata_ok else None
    has_helper, up_ple_split = _check_ple_split_in_blob(gguf_strata)
    if up_ple_split:
        ple_hint = ("possible-replacement", "validate_split references PLE table-only check in strata-upstream; boot-verify with --ple-gguf")
    elif has_helper:
        ple_hint = ("still-needed", "ple_gguf_table_only exists upstream but validate_split still lacks the exemption (verify on boot)")
    else:
        ple_hint = ("still-needed", "no split-validation exemption found in strata-upstream/main")
    results.append(
        evaluate_patch(
            "external-ple-q8-shard",
            "strata (Qwen3.8)",
            [
                ("gguf_reader.hpp validate_split PLE exemption", local_ple_split),
                ("native_dense.cpp external PLE handling", "per_layer_token_embd.weight" in dense_local),
            ],
            strata_ref,
            strata_ok,
            ple_hint,
        )
    )

    # 2. Qwen3.8 4x PCIe ASPM warmup in generate.cpp
    gen_local = _git_show(root, head, "engine/src/program/generate.cpp") or ""
    gen_strata = _git_show(root, strata_ref, "engine/src/program/generate.cpp") if strata_ok else ""
    local_warmup = bool(re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*4", gen_local[gen_local.find("probe_pcie_h2d_gbps") : gen_local.find("probe_pcie_h2d_gbps") + 1600])) if "probe_pcie_h2d_gbps" in gen_local else False
    up_probe_idx = (gen_strata or "").find("probe_pcie_h2d_gbps")
    up_probe_snip = (gen_strata or "")[up_probe_idx : up_probe_idx + 2000] if up_probe_idx >= 0 else ""
    if re.search(r"(warmup|ASPM|for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*[2-9])", up_probe_snip, re.I):
        warmup_hint = ("possible-replacement", "probe_pcie_h2d_gbps shows warmup/retry loop in strata-upstream; cold-link test needed")
    else:
        warmup_hint = ("still-needed", "no multi-copy warmup detected in strata-upstream generate.cpp")
    results.append(
        evaluate_patch(
            "qwen38-pcie-aspm-warmup",
            "strata (Qwen3.8)",
            [("generate.cpp 4x warmup loop in probe_pcie_h2d_gbps", local_warmup)],
            strata_ref,
            strata_ok,
            warmup_hint,
        )
    )

    # 3. PolyStrata STRATA_FORCE_BLOCK_DRAFT / own_blocks
    poly_hpp_local = _git_show(root, head, "engine/src/poly/engine.hpp") or ""
    poly_hpp_up = _git_show(root, poly_ref, "engine/src/poly/engine.hpp") if poly_ok else ""
    if "STRATA_FORCE_BLOCK_DRAFT" in (poly_hpp_up or ""):
        draft_hint = ("possible-replacement", "STRATA_FORCE_BLOCK_DRAFT exists upstream")
    elif "own_blocks()" in (poly_hpp_up or ""):
        draft_hint = ("verify-overlap", "upstream own_blocks() covers Inkling DFlash2; STRATA_FORCE_BLOCK_DRAFT remains a safety net for other partial-expert models")
    else:
        draft_hint = ("still-needed", "upstream engine.hpp lacks STRATA_FORCE_BLOCK_DRAFT and own_blocks()")
    results.append(
        evaluate_patch(
            "poly-force-block-draft",
            "strata-poly (Inkling)",
            [("engine/src/poly/engine.hpp STRATA_FORCE_BLOCK_DRAFT", "STRATA_FORCE_BLOCK_DRAFT" in poly_hpp_local)],
            poly_ref,
            poly_ok,
            draft_hint,
        )
    )

    # 4. PolyStrata cold-link PCIe retry (develop)
    poly_cpp_local = _git_show(root, head, "engine/src/poly/engine.cpp") or ""
    poly_cpp_up = _git_show(root, poly_ref, "engine/src/poly/engine.cpp") if poly_ok else ""
    has_local_poly_retry = "1500" in poly_cpp_local and "20.0" in poly_cpp_local and "probe" in poly_cpp_local.lower()
    up_has_retry = bool(re.search(r"(retry|wakeup|aspm|20\.0\s*\*?\s*1e9|1500)", poly_cpp_up or "", re.I)) and bool(re.search(r"link.*retry|pcie.*wake|best.*<\s*20", poly_cpp_up or "", re.I))
    results.append(
        evaluate_patch(
            "poly-pcie-cold-retry",
            "strata-poly (Inkling)",
            [("engine/src/poly/engine.cpp 20 GB/s / 1.5s retry", has_local_poly_retry)],
            poly_ref,
            poly_ok,
            ("possible-replacement", "upstream poly/engine.cpp shows retry/wakeup logic; verify with probe-gpu.sh")
            if up_has_retry
            else ("still-needed", "no cold-link PCIe retry detected in upstream poly/engine.cpp"),
        )
    )

    # 5. Lean Metal/SYCL prune
    metal_gone = not _git_exists(root, head, "engine/metal")
    sycl_gone = not _git_exists(root, head, "engine/sycl")
    results.append(
        evaluate_patch(
            "lean-prune-metal-sycl",
            "all targets",
            [("engine/metal removed", metal_gone), ("engine/sycl removed", sycl_gone)],
            poly_ref,
            poly_ok,
            ("fork-policy", "upstream retains Metal/SYCL by design; re-prune on any clean cut"),
        )
    )

    # 6. NemoChonk isolated CUDA engine + AVX-VNNI + W1/W2 IQ + PCIe retry + Vision + STOP/IMG_SUPER
    ncx_cmake = _git_show(root, head, "engine/src/nemochonk/CMakeLists.txt") or ""
    ncx_cpu = _git_show(root, head, "engine/src/nemochonk/ncx/ncx_cpu_expert_iq_avx2.cpp") or ""
    ncx_iq = _git_show(root, head, "engine/src/nemochonk/ncx/ncx_iq_experts.cuh") or ""
    ncx_main = _git_show(root, head, "engine/src/nemochonk/ncx/ncx_main.cu") or ""
    ncx_serve = _git_show(root, head, "engine/src/nemochonk/ncx/ncx_serve.inc") or ""

    up_ncx_main = _git_show(root, strata_ref, "engine/src/nemochonk/ncx/ncx_main.cu") if strata_ok else ""
    up_ncx_serve = _git_show(root, strata_ref, "engine/src/nemochonk/ncx/ncx_serve.inc") if strata_ok else ""
    up_ncx_cpu = _git_show(root, strata_ref, "engine/src/nemochonk/ncx/ncx_cpu_expert_iq_avx2.cpp") if strata_ok else ""

    results.append(
        evaluate_patch(
            "ncx-isolated-cmake-and-iq",
            "strata-nemochonk (NemoChonk)",
            [
                ("engine/src/nemochonk/CMakeLists.txt present", bool(ncx_cmake)),
                ("AVX-VNNI CPU IQ dispatch", "vnni" in ncx_cpu.lower() or "__AVXVNNI__" in ncx_cpu),
                ("W2 zero-lane guard", "iq_lane_x_nonzero<CODE>" in ncx_iq),
                ("W1 unrolled accumulator store", bool(re.search(
                    r"#pragma unroll\s+for \(int n = 0; n < NT; \+\+n\).{0,250}acc\[n\]",
                    ncx_iq, re.S))),
            ],
            strata_ref,
            strata_ok,
            ("possible-replacement", "upstream ncx_cpu_expert_iq_avx2.cpp mentions VNNI; diff before retiring")
            if ("vnni" in (up_ncx_cpu or "").lower())
            else ("still-needed", "no AVX-VNNI dispatch detected in strata-upstream ncx_cpu_expert_iq_avx2.cpp"),
        )
    )

    results.append(
        evaluate_patch(
            "ncx-pcie-wakeup-retry",
            "strata-nemochonk (NemoChonk)",
            [("ncx_main.cu PCIe retry present", "now_s() - probe_t0 < 1.5" in ncx_main and "best_gbs < acfg.cpu_off_link_gbs" in ncx_main)],
            strata_ref,
            strata_ok,
            ("possible-replacement", "upstream ncx_main.cu shows wakeup/retry logic; verify cold-link behavior")
            if bool(re.search(r"(retry|wakeup|1500.*ms|aspm)", up_ncx_main or "", re.I))
            else ("still-needed", "no cold-link retry detected in strata-upstream ncx_main.cu"),
        )
    )

    results.append(
        evaluate_patch(
            "ncx-vision-borrow-and-stop",
            "strata-nemochonk (NemoChonk)",
            [
                ("NCX_VISION_BORROW in ncx_serve.inc", "NCX_VISION_BORROW" in ncx_serve),
                ("NCX_IMG_CACHE_MIB in ncx_serve.inc", "NCX_IMG_CACHE_MIB" in ncx_serve),
                ("NCX_IMG_PP in ncx_serve.inc", "NCX_IMG_PP" in ncx_serve),
                ("NCX_IMG_SUPER in ncx_serve.inc", "NCX_IMG_SUPER" in ncx_serve),
                ("image STOP and cursor recovery", "if (stop_req()) break;" in ncx_serve
                 and "e.img_next = saved_img_next;" in ncx_serve),
            ],
            strata_ref,
            strata_ok,
            ("possible-replacement", "upstream ncx_serve.inc includes NCX_VISION_BORROW or NCX_IMG_SUPER; verify STOP + GPU borrow")
            if ("NCX_VISION_BORROW" in (up_ncx_serve or "") or "NCX_IMG_SUPER" in (up_ncx_serve or ""))
            else ("still-needed", "NCX_VISION_BORROW and NCX_IMG_SUPER absent from strata-upstream ncx_serve.inc"),
        )
    )

    return results


def format_markdown(results: list[dict[str, object]]) -> str:
    lines = [
        "# adastrata Patch Coverage & Upstream Overlap Check",
        "",
        "| Patch | Target | Local (`HEAD`) | Upstream Status | Detail |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        local = r["local_status"]
        if r["missing_markers"]:
            local += " (" + "; ".join(r["missing_markers"]) + ")"
        lines.append(
            f"| `{r['patch']}` | {r['target']} | **{local}** | `{r['upstream_status']}` (`{r['upstream_ref']}`) | {r['upstream_detail']} |"
        )
    lines.append("")
    lines.append("_Upstream status is a static hint. Verify actual boot, PCIe probe, or cancellation behavior before retiring any patch._")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rev", default="HEAD", help="Local git revision to inspect (default: HEAD)")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args(argv)

    results = run_checks(ROOT, head=args.rev)
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(format_markdown(results))

    missing_any = any(r["local_status"] != "present" for r in results)
    return 1 if missing_any else 0


if __name__ == "__main__":
    sys.exit(main())
