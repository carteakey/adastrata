# PolyStrata `polystrata-lean` (`carteakey/polystrata-lean`)

This branch (`polystrata-lean`) is a streamlined, minimal-bloat cut of **PolyStrata**, pinned to one
box: **RTX 4070 12 GB (Ada Lovelace, `sm_89`, 46 SMs)**, i5-12600K, 64 GB DDR5-5200, Linux.

One tree builds both served engines:

| binary | engine | model | role in L3MS |
| :--- | :--- | :--- | :--- |
| `build/strata` | `strata 0.1.66` | Qwen3.8-Flash-Next (Unsloth `UD-IQ2_XS` + external `Q8_0` PLE on NVMe) | `qwen38-flash-next-plat` (+ `-vision`, `-abliterated`, `-abliterated-vision`) |
| `build/strata-poly` | PolyStrata poly engine | Inkling 2 Mini (`GSQ-RCO IQ3_S` + DFlash 2 `Q8_0`) | `inkling-2-mini` |

Upstream PolyStrata documentation (install, all platforms, all models, API, troubleshooting) lives in
[`UPSTREAM_README.md`](UPSTREAM_README.md). Nothing below replaces it; this file only records what this
fork changes and what it measures on the 4070.

Base: PolyStrata `v0.2.20-poly.12` (upstream `main`, pruned re-slice, `strata` core `0.1.66`).

---

## Measured on the RTX 4070 (12 GB)

CachyOS, `performance` governor, DDR5-5200 4x16 GB, `bench-models/` harnesses in
[`carteakey/l3ms`](https://github.com/carteakey/l3ms).

| tier | quant | steady decode | prefill | notes |
| :--- | :--- | ---: | ---: | :--- |
| `qwen38-flash-next-plat` | `UD-IQ2_XS` + `Q8_0` PLE | **76.3 - 76.7 t/s** | pp2k / pp8k / pp32k **1,231 / 1,784 / 1,849 t/s** | 599 MiB free VRAM after capture, zero `#2065` warnings |
| `inkling-2-mini` | `GSQ-RCO IQ3_S` + DFlash 2 | **113.0 t/s** | pp2k / pp8k **2,379 / 2,477 t/s** | 2,567 / 3,072 experts in VRAM; 105.7 t/s on the previous poly.6 cut in the same harness |

Read decode with the tier's spread in mind: about 2 t/s run to run on the Qwen tier, so any claimed win
under ~3 t/s needs a paired control arm in the same boot. Quality is gated separately (teacher-forced
top-1/KLD against a llama.cpp f16 reference on identical token ids); Inkling vs the poly.6 cut read 97.5%
top-1, KLD 0.005, next-token within noise (`logs/results/inkling-quality-20261210/`).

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
`strata-poly` (1.54x slower on 12 GB), DSpark drafter on the same tier (slower decode and post-20K),
`--window 8` (post-20K regressed to 66.5 t/s), `--prompt-batch auto` on 12 GB with `w4a8` (evicted
1,994 MiB of experts per long prompt), and upstream `main`'s `STRATA_POLY_ASYNC_RETURN=1` default (~4%
pp2k here, so the served config pins `=0`).

---

## Rebuild

```bash
export PATH="/opt/cuda/bin:$PATH"
cmake -S engine -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_POLY=ON \
  -DSTRATA_BUILD_TESTS=OFF
cmake --build build --target strata strata-poly -j6
```

`-j6` avoids `nvcc` OOM (`rc 139`) while a model is resident.

## Policy

Never blindly rebase onto upstream. Intake order: (1) runtime switches, measured first because they need no
build; (2) isolated CUDA kernel cherry-picks; (3) a deliberate clean cut only when upstream ships verified
Ada `sm_89` wins. No engine refresh, quant, KV type or `STRATA_*` default flip reaches serving on speed
alone: it needs the teacher-forced quality gate first.
