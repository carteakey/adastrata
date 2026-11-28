# PolyStrata Lean (`carteakey/polystrata-lean`)

Minimal-bloat **Ada Lovelace (`sm_89`)** fork of [PolyStrata](https://github.com/simplexai-labs/PolyStrata) (`v0.2.20-poly.6`), tailored for an **RTX 4070 12 GB + i5-12600K + 64 GB DDR5** host running two daily-driver models from one clean codebase:

1. **`strata` (Strata `0.1.66` / `v0.2.20`) -> Qwen3.8-Flash-Next (`UD-IQ2_XS` + external `Q8_0` PLE, MTP Q2_0):**
   - **76.3–76.7 t/s** steady decode (`+2–3 t/s` over `strata-lean 0.1.45` with `599 MiB` free VRAM post-capture, zero `#2065` warnings)
   - **1,231 t/s** `pp2k` / **1,784 t/s** `pp8k` (+24.2%) / **1,849 t/s** `pp32k` via layer-major fused-IQ prefill
   - Strict routing (`STRATA_ROUTE_PRIOR=0`, `STRATA_ROUTE_TAIL_SKIP=0` by default) + 15 exact Ada `sm_89` speed switches
2. **`strata-poly` -> Inkling 2 Mini (`GSQ-RCO IQ3_S` + DFlash 2 Q8_0):**
   - **109.6 t/s** fresh (peaks `128.7`) / **112.5 t/s** edits / **100.2 t/s** post-20k decode
   - **2,219 / 2,431 / 2,297 t/s** `pp2k` / `pp8k` / `pp20k`

## Patches over `simplexai-labs/PolyStrata` `v0.2.20-poly.6`

- **Pruned non-Ada backends:** Removed `engine/metal/`, `engine/sycl/`, and Metal/SYCL CMake modules; defaulted `CMAKE_CUDA_ARCHITECTURES=89`, `STRATA_ENABLE_CUDA=ON`, and `STRATA_BUILD_TESTS=OFF`.
- **PolyStrata PR `#358` + `STRATA_FORCE_BLOCK_DRAFT=1`:** Native DFlash 2 speculative decoding for Inkling 2 Mini with opt-in block drafting on partial-expert 12 GB cards (`engine/src/poly/engine.hpp`).
- **PolyStrata PR `#373` (`cover()` multi-piece VRAM fix):** Reclaims idle `carry_map_` and widened `stage_map_` inside `Engine::cover()` so long cold-prefill prompts with images or `> max_read()` tokens never hit `no VRAM for the attention cache (2 MiB more)` ([upstream PR #373](https://github.com/simplexai-labs/PolyStrata/pull/373)).
- **External `Q8_0` PLE shard support:** Allows pairing an unquantized `Q8_0` PLE shard alongside multi-shard GGUF models in `gguf_reader.hpp` and `native_dense.cpp`.
- **PCIe ASPM Gen1->Gen4 probe warmup:** Runs 4 warmup H2D copies + sync in `probe_pcie_h2d_gbps()` before timing bursts so idle desktop RTX cards never mis-probe as Gen1/Gen2 (`5.9–8.5 GB/s`) and throttle `pcie_frac` to `0.10`.

## Build (`sm_89`)

```bash
cmake -S engine -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_BUILD_POLY=ON \
  -DSTRATA_BUILD_HY4=OFF \
  -DSTRATA_BUILD_SPLIT=OFF
cmake --build build --target strata strata-poly -j$(nproc)
```

Upstream documentation is preserved in [`UPSTREAM_README.md`](UPSTREAM_README.md).
