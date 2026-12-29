# adastrata (`carteakey/adastrata`)

The consolidated Ada Lovelace fork for L3MS, pinned to one box: **RTX 4070 12 GB (Ada Lovelace, `sm_89`,
46 SMs)**, i5-12600K, 64 GB DDR5-5200, Linux. Formerly `carteakey/polystrata-lean` (the branch keeps that
name for now): the repo was renamed when `carteakey/strata-lean` was archived and the NemoChonk work began
folding in (see [Consolidation](#consolidation)).

The develop branch builds three engines. Each model keeps its own deployment and rollback path.

| binary | engine | model | role in L3MS |
| :--- | :--- | :--- | :--- |
| `build/strata` | `strata 0.1.66` | Qwen3.8-Flash-Next (Unsloth `UD-IQ2_XS` + external `Q8_0` PLE on NVMe) | `qwen38-flash-next-plat` (+ `-vision`, `-abliterated`, `-abliterated-vision`) |
| `build/strata-poly` | PolyStrata poly engine | Inkling 2 Mini (`GSQ-RCO IQ3_S` + DFlash 2 `Q8_0`) | `inkling-2-mini` |
| `build-ncx/strata-nemochonk` | ncx 0.1.96 | NemoChonk Nano 95B-A7B IQ3_S + vision | Integration candidate for `nemochonk-95b-a7b-iq3s-vision` |

Upstream PolyStrata documentation (install, all platforms, all models, API, troubleshooting) lives in
[`UPSTREAM_README.md`](UPSTREAM_README.md). Nothing below replaces it; this file only records what this
fork changes and what it measures on the 4070.

Base: PolyStrata `v0.2.20-poly.12` (upstream `main`, pruned re-slice, `strata` core `0.1.66`).

---

## Consolidation

- **`carteakey/strata-lean` is archived.** `vendor/strata-lean` (`0.1.45`) stays on disk in l3ms as the
  archived fallback and bench reference, with its 18 local commits preserved on branch `strata-lean` and
  tag `strata-lean-v0145-archive`.
- **develop** starts at `polystrata-lean` (`d0dfb7d29`, PolyStrata `3649b66fa`). Keep the default branch for rollback. Reserve main for qualified builds.
- **NemoChonk** comes from [ncx-0244](https://github.com/carteakey/adastrata/commit/3f4f6c064) (Strata v0.2.44, `464a7bde8`). The Linux CUDA target reuses stb and zstd-dec. Its newer headers and quantization sources stay under [compat](engine/src/nemochonk/compat) with a separate CMake project. Keep the paired ncx Python control package. The separate [image patch](https://github.com/carteakey/adastrata/commit/5a3b8b8c8) adds cancellation checks and optional batching (`NCX_IMG_SUPER=1`). The two-slot experiment is archived as `archive/2026-12-29/bench-ncx-11742`.
- **Qwen4 and Glimmer** still require their external engine and control packages. The measurements below predate integration.

### Archived branches

Only `develop` and `polystrata-lean` remain active. All ten retired branch tips are [tagged](https://github.com/carteakey/adastrata/tags) under `archive/2026-12-29/<old-branch>`, including the five `local/` experiments. The daily vision source is `archive/2026-12-29/ncx-0244`. The additional `archive/2026-12-29/ncx-0242-topk` tag pins the exact text fallback.

```bash
git fetch origin 'refs/tags/archive/2026-12-29/*:refs/tags/archive/2026-12-29/*'
git worktree add --detach ../ncx-rollback refs/tags/archive/2026-12-29/ncx-0244
```

## RTX 4070 profiles

[Common hardware](profiles/rtx4070-12gb/common.json) describes the build target. Each sibling JSON specifies the compatible model and engine, plus any required settings. Deployment paths, weights, controls and serving configuration remain local to the caller. The checker validates selected configuration fields. It does not inspect model weights or detect the host GPU.

```bash
python3 tools/ada_profile.py inkling "$CONTROL_JSON"
python3 tools/ada_profile.py inkling "$CONTROL_JSON" --arm /tmp/inkling-before
python3 tools/ada_profile.py inkling "$CONTROL_JSON" --arm /tmp/inkling-test --candidate
python3 -m unittest discover -s tools -p test_ada_profile.py
```

Use a fresh directory for each arm. The tool copies the expert profile when present, writes engine.json with a separate log and leaves the input unchanged. Start the matching control with `--host 127.0.0.1 --port 18089` under a private router. Use `--candidate` only for qwen38, inkling or nemochonk. For an independent NemoChonk memory trial add `--experiment memory`. Keep it off during source comparisons. Check the control's environment too, since launcher overrides may change these settings.

## Measured on the RTX 4070 (12 GB)

CachyOS, `performance` governor, DDR5-5200 4x16 GB, `bench-models/` harnesses in
[`carteakey/l3ms`](https://github.com/carteakey/l3ms).

| tier | quant | steady decode | prefill | notes |
| :--- | :--- | ---: | ---: | :--- |
| `qwen38-flash-next-plat` | `UD-IQ2_XS` + `Q8_0` PLE | **76.3 - 76.7 t/s** | pp2k / pp8k / pp32k **1,231 / 1,784 / 1,849 t/s** | 599 MiB free VRAM after capture, zero `#2065` warnings |
| `inkling-2-mini` | `GSQ-RCO IQ3_S` + DFlash 2 | **113.0 t/s** | pp2k / pp8k **2,379 / 2,477 t/s** | 2,567 / 3,072 experts in VRAM; 105.7 t/s on the previous poly.6 cut in the same harness |
| NemoChonk Nano 95B-A7B, **candidate worktree, not this tree** | `MXFP4_MOE` | **50.17 t/s** steady (OMNI-V4); **67.25 t/s** peak with `--mtp-depth 2` | **237 - 247 t/s** steady at `--chunk 512` | 75 / 512 expert slots per layer (2,100 of 14,336 experts); 7.0 s / 0.68 GiB cold load |

Read decode with the tier's spread in mind: about 2 t/s run to run on the Qwen tier, so any claimed win
under ~3 t/s needs a paired control arm in the same boot. Quality is gated separately (teacher-forced
top-1/KLD against a llama.cpp f16 reference on identical token ids); Inkling vs the poly.6 cut read 97.5%
top-1, KLD 0.005, next-token within noise (`logs/results/inkling-quality-20261210/`), and the served
Qwen3.8 build reads 93.6% top-1 over 4,088 teacher-forced positions
(`logs/results/qwen38-tailskip-20261216/`).

Two engine questions closed on 2026-12-16, both rejected on measurement:

- **Upstream Strata `0.1.81` on the Qwen3.8 plat tier.** A bracketed `0.1.66 -> 0.1.81 -> 0.1.66` ladder
  read **-30% decode, -23% pp8k, +67% host reads per token**. The mechanism is ~5 GB more anonymous host
  memory, which on a 64 GB box comes out of the page cache holding the streamed expert blobs. Not
  promoted; the tier stays on `0.1.66` (`docs/engine-map.md` in l3ms).
- **`STRATA_ROUTE_TAIL_SKIP=6/7` on the same tier.** +25 to +32% decode, but -1.9 to -2.0 pp top-1
  against same-GGUF llama.cpp f16, 4.5 binomial standard errors over the noise floor. Fails the quality
  gate; the tier keeps `=0` (`logs/results/qwen38-tailskip-20261216/`).

The NemoChonk candidate row, measured 2026-12-18 in the candidate worktree
(`logs/results/nemochonk-20261218/`): prefill is bound by streaming 38.3 GiB of non-resident experts out
of DDR5 at 17-18 GiB/s, not by the GPU, so the serving recipe is `--chunk 512`, 10 CPU threads and
`STRATA_PCIE_COLD_PREFILL=0` (the auto-selected PCIe to WMMA-TC cold lane is up to -66%). Cold request #1
reaches 42.4 t/s with a calibrated `.eprof` plus CUDA graphs. Still outstanding before any promotion:
the same-GGUF llama.cpp MTP parity row and the teacher-forced top-1 / KLD gate against llama.cpp f16 KV.

---

## Fork changes

### 1. Pruned bloat and pinned the build

- **627 files, +383 / -270,182 lines** removed: `engine/metal/`, `engine/sycl/`, their tests, ROCm
  tuning headers, macOS/Intel setup paths.
- `CMAKE_CUDA_ARCHITECTURES=89` for the lean cut, `STRATA_BUILD_TESTS=OFF`.
- Binaries: `build/strata` 78 MB, `build/strata-poly` 79 MB.

### 2. Carry-forward patches (everything else is upstream)

- **`141a54a2` external `Q8_0` PLE shard + PCIe ASPM warmup.** The shard half lets a table-only GGUF
  (`per_layer_token_embd.weight` alone) through `GgufModel::validate_split()` and the native dense loader
  (`served_names`, `weight_bytes_for`, `load`) so the 54.4 GB `Q8_0` PLE table can live on NVMe via mmap.
  The warmup half sends 4 copies before timing in `probe_pcie_h2d_gbps()`: a single warmup copy can leave
  all four timed bursts straddling the Gen1 to Gen4 ASPM transition and clamp `pcie_frac`, which measured
  -15 t/s.
  *Both halves are still required. Upstream Strata `0.2.21+` gained `--ple-gguf` and a content-based
  `ple_gguf_table_only()` helper, but that helper is only consulted on the PLE load path, not in split
  validation: on a clean `v0.2.32` tree the engine still stops with `... does not declare itself shard 3 of
  3 of this model (split.count / split.no / split.tensors.count)`.*
- **`67048a33` `STRATA_FORCE_BLOCK_DRAFT=1`.** PolyStrata gates `block_guess_` behind `all_cached()`, so the
  DFlash 2 drafter never fires on a 12 GB card where only ~2,567 of 3,072 experts are resident. This switch
  enables it for partial-expert cards. Served as `=1` on `inkling-2-mini`.
- **`be488820` prune + re-slice** onto PolyStrata `main`, the commit this branch is cut at.

### 3. Not carried

Rejected on measurement, recorded so nobody re-runs them: upstream `strata-inkling` in place of
`strata-poly` (1.54x slower on 12 GB in the 2026-11-24 shootout, ~10% behind on the 2026-12-16 re-check,
still not promoted), PolyStrata `poly.16-rc.2` for `inkling-2-mini` (does not boot on 12 GB; the
`--vram-pool` sizing across poly.13 to poly.16, so out on capability, not speed), DSpark drafter on the
same tier (slower decode and post-20K), `--window 8` (post-20K regressed to 66.5 t/s), `--prompt-batch
auto` on 12 GB with `w4a8` (evicted 1,994 MiB of experts per long prompt), upstream `main`'s
`STRATA_POLY_ASYNC_RETURN=1` default (~4% pp2k here, so the served config pins `=0`), upstream Strata
`0.1.81` on the Qwen3.8 tier and `STRATA_ROUTE_TAIL_SKIP=6/7` (both above).

Candidate-worktree dead ends, recorded the same way: the PCIe to WMMA-TC cold-expert prefill lane (up to
-66%), the 32-token cold-expert group (register spill in the AVX2 multi-token kernel costs more than the
saved re-read; 8 tokens is the register optimum), `GR_NORM_FAST` (-6.3 t/s on `sm_89`), and 12-thread
decode (E-core/SMT oversubscription).

---

## Rebuild

```bash
export PATH="/opt/cuda/bin:$PATH"
JOBS=4 NCX_BUILD_TESTS=ON tools/build-ada.sh
```

Requires Linux x86-64, Ninja, CMake, a CUDA toolkit supporting sm_89 and a compatible C++20 host compiler. Omit NCX_BUILD_TESTS for production binaries. The optional targets are `build-ncx/ncx_cpu_expert_test` and `build-ncx/ncx_vision_test`.

## Policy

Never blindly rebase onto upstream. Intake order: (1) runtime switches, measured first because they need no
build; (2) isolated CUDA kernel cherry-picks; (3) a deliberate clean cut only when upstream ships verified
Ada `sm_89` wins. No engine refresh, quant, KV type or `STRATA_*` default flip reaches serving on speed
alone: it needs the teacher-forced quality gate first. The consolidation follows the same order: the
NemoChonk port enters as opt-in switches and isolated kernels, and only a measured, quality-gated win
becomes a default.
