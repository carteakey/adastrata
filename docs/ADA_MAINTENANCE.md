# adastrata maintenance plan

Decision recorded 2026-12-29. Keep **adastrata** as the project and repository name. Ada identifies the NVIDIA architecture we tune for. Strata identifies the engine family. The RTX 4070 12 GB is the first measured hardware profile. Keep card names in [profiles](../profiles/rtx4070-12gb) so another Ada card can have its own settings and results.

Use `adastrata-*` for skills that operate on this fork. Keep `strata-*` for work across the wider engine family, including packaged builds. Keep the executable names `strata`, `strata-poly` and `strata-nemochonk` so existing controls can launch them.

## What exists today

- The [build script](../tools/build-ada.sh) builds Qwen3.8, Inkling and NemoChonk targets from one checkout. Each can be qualified and rolled back independently. NemoChonk still needs its paired Python control. Qwen4 and Glimmer use external packages.
- The [fix inventory](ADA_FIXES.md) records source revisions, activation conditions, evidence and outstanding quality checks. The [profile checker](../tools/ada_profile.py) checks selected settings and prepares isolated benchmark configurations.
- GitHub has two active branches. `polystrata-lean` is the default and stable lean baseline. `develop` holds the integrated candidate. [Eleven archive tags](../README.md#archived-branches) preserve ten retired tips and the exact NemoChonk text fallback.
- L3MS owns deployment, model paths, GPU scheduling, benchmark harnesses and raw measurements. The fork owns source, build instructions, hardware compatibility and patch history. L3MS GitHub Issues tracks committed integration work.

## Upstream tracking

Keep the two GitHub branches. Track both upstream projects locally in the integration checkout. A remote-tracking ref is a local record of another repository's branch. Fetching it does not change a serving tree.

| Source | Local tracking ref | Comparison baseline | Status |
|---|---|---|---|
| [PolyStrata](https://github.com/simplexai-labs/PolyStrata) | `upstream/main` | `3649b66fa` | Active remote (`tools/upstream-baselines.json`). Follow the lean cut, PolyStrata kernels and Inkling. |
| [Strata](https://github.com/Niko1221/Strata) | `strata-upstream/main` | `464a7bde8` for ncx | Active remote (`tools/upstream-baselines.json`). Review core changes and NemoChonk against their respective source revisions. |

The two projects have different histories. Record the exact source commit for each component and the fetched tip used for each review. Compare Qwen3.8 against its PolyStrata cut first. Inspect original Strata changes separately for applicable ports. Do not apply the ncx baseline to every engine.

The earlier proposal for GitHub branches `upstream/polystrata` and `upstream/strata` remains an option if shared mirrors become necessary. Local tracking comes first. Any future mirrors should match upstream exactly. Keep fork edits on develop and avoid wholesale upstream merges or rebases.

After qualification, create `main` from an accepted revision and make it the stable default. Preserve the previous baseline by tag before retiring `polystrata-lean`. Keep develop for integration. No default switch is scheduled.

## Maintenance workflow

1. Fetch both upstreams, record revisions and identify changes affecting CUDA, expert placement, memory, drafting, vision and controls.
2. Compare each candidate with the [fix inventory](ADA_FIXES.md). Check whether upstream already solves the problem. Verify behavior before retiring a patch.
3. Try runtime settings first. Port isolated changes into a candidate worktree when source changes are needed. Consider a fresh lean cut only for measured Ada benefits.
4. Build all three targets. Check device architecture, CLI compatibility, model fit, tokenizer and control compatibility. Keep the baseline binaries available.
5. In L3MS, compare live, candidate and live again with unchanged settings and isolated expert profiles. Record link bandwidth, memory, time to first token and steady decode. Exercise long context, cache reuse, tools, images, cancellation and recovery where supported.
6. Require teacher-forced top-1 and full-vocabulary divergence on identical token IDs, a repeated reference and individual ablations for bundled changes. Follow the L3MS quality thresholds. Top-64 agreement alone leaves this gate open.
7. Promote one qualified model at a time. Record the source revision, evidence and rollback path. Restore the previous binary, control and config together on failure. Keep rejected results so later reviews can use them.

### Command ownership

| Fork command | Status | Responsibility |
|---|---|---|
| [tools/sync-upstream.sh](../tools/sync-upstream.sh) | Available | Fetch the two local tracking refs and report exact revisions against [tools/upstream-baselines.json](../tools/upstream-baselines.json). Leave the working tree, deployment and GitHub branches untouched. |
| [tools/audit-upstream.sh](../tools/audit-upstream.sh) | Available | Compare each upstream with its pinned component baseline, filter non-Ada noise, list new runtime env switches and rank relevant changes for review. |
| [tools/build-ada.sh](../tools/build-ada.sh) | Available | Build the three sm_89 binaries with separate CMake configurations. |
| [tools/check-patches.sh](../tools/check-patches.sh) | Available | Verify local patch coverage on HEAD and flag likely upstream replacements for manual verification. |

## L3MS skills to update

These are proposed changes. The existing cherry-pick audit and build helpers still target the historical `vendor/strata-lean` checkout. Leave that checkout untouched. Update both `.agents/skills/` and the matching `.claude/skills/` links, then check callers and script paths.

| Priority | Skill | Change |
|---|---|---|
| P0 | `strata-cherry-pick` → `adastrata-cherry-pick` | Rename and rewrite the source-porting workflow. Replace legacy checkout discovery, build and benchmark helpers. |
| P0 | `strata-engine-refresh` | Keep the name. Coordinate upstream releases, fork builds, packaged engines, compatibility and promotion. |
| P0 | `strata-tuning` | Keep the name. Use hardware profiles, check PCIe readings and isolate per-model switches. |
| P1 | `inference-optimisation` | Route shared Ada CUDA changes to this fork. |
| P1 | `inkling-refresh` | Check link wakeup, partial expert residency, block drafting and synchronous return. |
| P1 | `qwen4exp-refresh` | Distinguish external Qwen4 packages from source-built Qwen3.8. |
| P1 | `chonk-refresh` | Keep focused on MegaChonk and chonk.cpp. Route ncx changes through adastrata. |
| P2 | `strata-tokens` | Resolve the correct tokenizer and control for each engine. |
| P2 | `model-launch` and `model-inventory-manager` | Recognize the consolidated layout and external package boundaries. |
| New | `adastrata-upstream-audit` | Interpret the upstream comparison, identify overlapping patches and prioritize candidate ports. |
| New | `adastrata-qualify` | Coordinate builds, L3MS benchmarks, quality checks and regression reports for supported models. |

## Documentation to update

| Repository | Files and scope |
|---|---|
| adastrata | Keep [README](../README.md) and [ADA_FIXES](ADA_FIXES.md) as the entry point and patch inventory. Update `AGENTS.md` for fork-specific rules while retaining upstream attribution. |
| adastrata | Add `docs/ARCHITECTURE.md`, `docs/UPSTREAM.md` and `docs/QUALIFICATION.md` as implementation details settle. Add `CHANGELOG.md` for fork releases and `profiles/README.md` for reusable hardware rules. Link the detailed guides here as they replace the corresponding plan sections. |
| L3MS | Reconcile `AGENTS.md`, `docs/engine-map.md`, `docs/strata-lean.md` and `docs/strata-tuning-matrix.md` with current serving paths and fork ownership. Keep historical measurements intact. |
| L3MS | Integrate the reviewed `docs/adastrata-consolidation.md`, evidence and model-page changes from `bench/nemo-qualify-28` into main. Distinguish deployed settings from experiments. |

## Inference investigations

These are research questions. Each needs a measured control before making a performance claim.

| Priority | Investigation | Models |
|---|---|---|
| High | Compare the three PCIe probe policies and test cold-start consistency. | All three built targets |
| High | Measure safe VRAM budgets and expert cache allocation per model. | All three built targets |
| High | Complete full-vocabulary quality comparisons. | Strata family |
| High | Explain the spread in repeated live decode measurements. | Qwen3.8 |
| High | Isolate scratch buffer and prefill limit effects on short and long requests. | NemoChonk first |
| Medium | Profile CUDA graph and launch overhead, shared memory use and register pressure. | Applicable CUDA kernels |
| Research | Assess native source support, including controls, tokenizers and drafters. | Qwen4 and Glimmer separately |

## Execution order

The first maintenance pass covers steps 1 through 6. This document completes step 1.

1. Record the maintenance architecture and naming decision.
2. Review and integrate the outstanding L3MS documentation without overwriting concurrent work. Revisit [L3MS issue 66](https://github.com/carteakey/l3ms/issues/66) to record who owns ncx and what remains to qualify it.
3. Establish both upstream tracking refs and pin the comparison baselines.
4. Rename and rebuild the cherry-pick skill.
5. Update dependent skills, scripts and links. Add the audit and qualification workflows.
6. Implement automated upstream comparison and patch checks.
7. Run the first complete audit and rank candidate changes.
8. Qualify develop for stable promotion, preserving independent model rollback.
9. Resume kernel optimization using the results.
