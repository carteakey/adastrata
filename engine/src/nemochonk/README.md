# strata-nemochonk (vendored)

Native Strata engine for Mistral 5 NemoChonk (Nano-95B-A7B and Flash-422B), CUDA + AVX2, Ada
`sm_89`. Vendored here from the NemoChonk work branch: upstream `RubenTorney/Strata`
(`feat/nemochonk-nano-95b`, the raw-mmap / GPU-convert / device-route line of work) plus the local
Ada patches described below.

## Build status in this tree

**Not buildable here yet, on purpose and by name.** The target links two SK-codec translation units
from the upstream Strata quant generation:

- `src/quant/sk_codecs_base.cpp`
- `src/quant/x86/sk_codecs_avx2.cpp`

This repository carries the PolyStrata quant layer (`src/quant/{dequant,dispatch,dot_generic,isa,...}
plus `src/quant/x86/{act,dot}_*.cpp`), which is a different generation with a different API. Wiring
the engine in means either porting `nc_sk_dispatch.cpp` onto the PolyStrata quant API or vendoring
those two TUs, and vendoring them would fork the quant layer, which this repo exists to avoid.

`engine/CMakeLists.txt` therefore skips the target with a stated reason instead of failing the
configure:

```text
-- strata-nemochonk: vendored sources present but not buildable in this tree
   (SK codec TUs are upstream-Strata generation; see src/nemochonk/README.md)
```

## Building it today (standalone, against the Strata tree)

The engine is a self-contained CMake project and this is how the measured builds were produced:

```bash
cmake -G Ninja -S engine/src/nemochonk -B build-nemochonk \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-nemochonk -j6      # strata-nemochonk + nc_unit_test
./build-nemochonk/nc_unit_test         # 39 checks, all must pass
```

Sources it consumes from the repository root: `include/strata/{quant/sk_codecs,kernels/dp4a,
spec/suffix_drafter}.hpp`, `third_party/stb/stb_image.h`, and (in the standalone tree) the two SK
codec TUs named above.

## Runtime switches this engine serves with

```text
NC_RAW_MMAP_EXPERTS=1        read experts straight from the mapped GGUF (no repack, no SSD spill)
NC_GPU_RAW_CONVERT=1         MXFP4 -> OCP conversion on the copy stream (~7 us/expert)
NC_VRAM_TRIM=1               CUDA stack 1024 -> 256 B, +50 MiB free VRAM for expert slots
NC_DEVICE_ROUTE=1            route resident experts on the device for 1 <= T <= 6
NC_EVICT_DENSE_CACHE=1       drop dead shard page cache AFTER expert placement (11 GiB reclaimed)
NC_PREFILL_*                 see the prefill notes below
STRATA_PCIE_COLD_PREFILL=0   keep cold prefill experts on the CPU AVX2 pool (see below)
NC_CPU_THREADS_PREFILL=<n>   cold-expert threads for batches >= 32 tokens; --cpu-threads stays the
                             decode budget
```

## Measured on the reference box (RTX 4070 12 GB, i5-12600K, 64 GB DDR5)

Decode, clean idle box, 384-token probes, bracketed arms: **50.17 tok/s** steady mean with
`--cuda-graph 1` and a calibrated `.eprof` profile (7.0 s cold load, 0.68 GiB read, 0 disk spill),
and **67.25 tok/s peak** with `--mtp-depth 2` plus `NC_MTP_VRAM_SLOTS=16` at 67.5% mean draft
acceptance. Evidence: `logs/results/nemochonk-20261218/sweep/champ-v4/`.

Prefill (engine `--bench --pp`, warm pass 2/3 inside one process, never pass 1):

| what | result |
| :--- | :--- |
| steady prefill, chunk 512 | **237-247 tok/s** |
| first prefill after load | 2-3.4x slower (VRAM LRU still filling, page cache cold) |
| chunk 1024 / 2048 / 4096 | 180 / 152 / 135 tok/s at pp4096, all worse than 512 |
| `--cpu-threads` 1 / 6 / 10 / 16 | 35 / 208 / 268 / **288** tok/s |
| cold-expert PCIe->WMMA-TC lane | **-66%** regression; auto mode selects it anyway, so force it off |
| 32-token cold-expert group | -22% / -25%: one `__m256` accumulator per token spills the register file |

Why prefill is stuck near 240: a prefill chunk touches essentially all 512 experts per layer, so
38.3 GiB of non-resident expert weights cross DDR5 per 512-token chunk, at a measured 17-18 GiB/s
aggregate. DDR5 on this box is worth ~55 GB/s, so the gather runs at about a third of the memory it
has. Evidence and the correction trail: `logs/results/nemochonk-20261218/sweep/prefill-ab/`.

## What is not done

- The mandatory quality gate: teacher-forced top-1 / KLD against `llama.cpp` f16 KV on identical
  token ids, with the paired McNemar counts the gate now emits. Nothing here is promoted on speed.
- Serving: no `llama-swap.yaml` entry, no schema, no promotion.
- The SK-codec port described at the top.
- Upstream PRs #61 (`.strata v3.1 Compact`, 35.53 GiB for this model) and #63 (DMTP5 drafter) would
  cut the bytes that make prefill bandwidth-bound. They are the next real lever, not another kernel.

## Provenance

Vendored from the local work branch, which is itself `RubenTorney/Strata` `feat/nemochonk-nano-95b`
plus local commits: raw-mmap AVX2 experts, GPU raw->OCP converter, VRAM trim, device routing for
T<=6, PTX-free `.eprof` SIGTERM flush, dense page-cache eviction, `NC_MTP_VRAM_SLOTS`, PR #47's T<=6
CUDA graphs and one-kernel MTP rollback, and the prefill thread budget above.
