# Outbound Upstream PR & Issue Drafts

> **Status: DRAFT — DO NOT POST PUBLICLY WITHOUT EXPLICIT USER APPROVAL.**
>
> Verified against live upstream refs (`simplexai-labs/PolyStrata` `upstream/main` `929e0abdd`, `Niko1221/Strata` `strata-upstream/main` `d339af10f`) on 2026-12-29. Each draft below is self-contained, minimal, and backed by reproducible RTX 4070 12 GB (`sm_89`) + i5-12600K evidence.

---

## Draft 1 — PR to `simplexai-labs/PolyStrata`

- **Target repo:** `simplexai-labs/PolyStrata` (`engine/src/poly/engine.cpp`, `Engine::probe_h2d_gbps()`)
- **Fork commit:** [`bff707d4d`](https://github.com/carteakey/adastrata/commit/bff707d4d3b20f7b2a659f0b4e8c154c2a53688f) (+7/-2 lines)
- **Proposed title:** `poly: retry cold PCIe H2D bandwidth probe up to 1.5 s before selecting expert swap budget`

### Proposed PR Body

#### Problem
On Linux desktop GPUs with PCIe ASPM enabled (tested on RTX 4070 12 GB, PCIe Gen4 x16, driver `620.85.02`), the GPU sits idle during GGUF loading and `--lock-experts` host pinning long enough to down-clock back to PCIe Gen1. `Engine::probe_h2d_gbps()` currently performs only 4 bursts (1 warmup + 3 timed 16 MiB H2D copies), which complete in ~20 ms — before the link finishes training back up to Gen4.

When this happens, `STRATA_POLY_TRIM_STACK` records `3.3–6.7 GB/s` instead of `~24.6 GB/s` and permanently clamps `expert swaps` to `9–17` (out of `base 128`) for the entire server lifetime:

- Across 6 consecutive cold starts of Inkling 2 Mini (`GSQ-RCO IQ3_S` + `DFlash 2`, 256K FP8 KV) on an RTX 4070, **5 of 6** starts hit `3.3–6.7 GB/s` (`9–17` swaps), dropping steady decode from `122.6–124.5 tok/s` down to `111.7–117.6 tok/s` (`-5` to `-11 tok/s`) and inflating short-prompt TTFT (`0.335 s -> 0.862 s`).
- Even running an external CUDA H2D warmup right before process launch did not prevent the issue because the card returns to Gen1 during model load.

#### Fix
Keep the original 4 bursts unchanged when the link is already warm (`>= 20.0 GB/s`). If the best measured bandwidth after 4 bursts is still `< 20.0 GB/s`, log one stderr line and continue probing up to a hard `1500 ms` deadline, retaining the peak measured rate (so genuinely slower PCIe 3.0 / x4 hosts still select the right swap count without stalling startup):

```cpp
    const auto deadline = Clock::now() + std::chrono::milliseconds(1500);
    for (int it = 0; it < 4 || (best_gbps < 20.0 && Clock::now() < deadline); ++it) {
        if (it == 4) {
            std::fprintf(stderr, "strata-poly: cold H2D estimate %.1f GB/s, retrying up to 1500 ms\n", best_gbps);
        }
```

#### Verification
- **Isolated cold-link probes (after 6 s idle):** original measured `3.34 / 3.35 GB/s`; patched recovered `24.80 GB/s` in `274 ms` and `24.36 GB/s` in `170 ms` (both started at `3.3 GB/s`).
- **Live server & private-router brackets:** 100% of starts recovered `24.6–24.8 GB/s -> 63–64 swaps` (`122.60` / `124.15 tok/s` steady decode); verified live cold start recovered `3.3 GB/s -> 24.6 GB/s` immediately on boot.
- **Quality:** Full-vocabulary teacher-forced `poly_logits_dump` (`1,024` positions, 200,058 vocab, `--loop-bf16`) measured KLD `0.00271 / 0.00370` vs unpatched run-to-run noise floor `0.00420` (no math or kernel code touched).
- **Simulated edge cases:** Verified warm link, delayed wakeup, slow-host timeout (`1500 ms` cap), and CUDA transfer failure handling.

---

## Draft 2 — PR to `Niko1221/Strata`

- **Target repo:** `Niko1221/Strata` (`engine/include/strata/artifact/gguf_reader.hpp`, `engine/src/core/native_dense.cpp`)
- **Fork commit:** [`141a54a29`](https://github.com/carteakey/adastrata/commit/141a54a292d04a7cbac53585add42760d5c38213) (+9/-2 lines)
- **Proposed title:** `gguf: allow single-tensor external PLE shard (--ple-gguf) in split validation and native dense loader`

### Proposed PR Body

#### Problem
When pairing a split model (e.g., Unsloth `Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf`, `split.count=3`) with an unquantized external `Q8_0` PLE shard from a different split family (e.g., `Qwen3.8-Flash-Next-GSQ-RCO-Q8_0-PLE-00002-of-00002.gguf`, containing only `per_layer_token_embd.weight`), `GgufModel::validate_split()` rejects the shard because its `split.count` / `split.no` headers do not match the base model's split family (even after `#12271` relaxed `split.tensors.count`). `NativeDense::{served_names, weight_bytes_for, load}` also try to validate or scan the external PLE shard as a dense weight shard.

#### Fix
Recognize a single-tensor shard whose sole tensor is `per_layer_token_embd.weight` (`g.tensors().size() == 1 && g.tensors().front().name == "per_layer_token_embd.weight"`):
1. Exempt it from the `split.count / split.no / split.tensors.count` check in `GgufModel::validate_split()` (while keeping strict validation on all normal model shards).
2. Skip it in `NativeDense::served_names()`, `NativeDense::weight_bytes_for()`, and `NativeDense::load()`, since the PLE loader maps it separately from NVMe.

#### Verification
- Tested on RTX 4070 12 GB + i5-12600K (`64 GB DDR5`) loading `Qwen3.8-Flash-Next-UD-IQ2_XS` + `54.4 GB` external `Q8_0` PLE shard via `--ple-gguf` (`43.8K rows/s` NVMe mmap direct read, `19,803`-token recall pass, strict validation preserved for mismatched regular shards).

---

## Draft 3 — PR to `Niko1221/Strata` (NemoChonk `ncx` CPU IQ AVX-VNNI)

- **Target repo:** `Niko1221/Strata` (`engine/src/nemochonk/ncx/ncx_cpu_expert_iq_avx2.cpp`)
- **Fork reference:** `archive/2026-12-29/ncx-0244` (`6579148ab`, carried in `adastrata` `develop` via `423cf3cf5`)
- **Proposed title:** `ncx: add runtime-dispatched AVX-VNNI path and Q8_K reuse for CPU IQ experts`

### Proposed PR Body

#### Problem
Consumer Alder Lake / Raptor Lake / Arrow Lake CPUs (e.g., i5-12600K) and Ryzen Zen 4/5 without AVX-512 enabled support **AVX-VNNI** (`vpdpbusd` on 256-bit YMM registers), which `ncx_cpu_expert` does not currently dispatch for `IQ` CPU experts (upstream `ncx_cpu_expert.cpp` only dispatches `avx512vnni`). Additionally, `Q8_K` activation preparation can be reused across expert rows on the AVX2/AVX-VNNI path.

#### Fix
Add a runtime-dispatched AVX-VNNI (`__builtin_cpu_supports("avxvnni")`) kernel alongside the existing AVX2 fallback in `ncx_cpu_expert_iq_avx2.cpp` and reuse prepared `Q8_K` activation blocks across rows.

#### Verification
- `ncx_cpu_expert_test --iq-test --threads 1` and `--threads 8`: **PASS** on Intel i5-12600K (AVX-VNNI).
- Safe runtime dispatch: falls back cleanly to plain AVX2 on CPUs without AVX-VNNI.

---

## Draft 4 — PR to `Niko1221/Strata` (NemoChonk `ncx` Conversation-Cache Checkpoint Cap)

- **Target repo:** `Niko1221/Strata` (`engine/src/nemochonk/ncx/ncx_main.cu`, `engine/src/nemochonk/ncx/ncx_serve.inc`)
- **Fork commit:** [`7bde81d64`](https://github.com/carteakey/adastrata/commit/7bde81d6445142c778a3d06782eec2e616ab0755) (+112/-19 lines)
- **Proposed title:** `ncx: add opt-in --conversation-cache-ckpts N cap to bound per-conversation parked RAM`

### Proposed PR Body

#### Problem
In `ncx serve` with `--conversation-cache-mib`, `ncx_park_save()` snapshots every eligible live recurrent checkpoint (`up to max_ckpts=12`, each holding 32 GDP recurrent layers, ~24–27 MiB/checkpoint). On long multi-turn chats parked across multiple slots, retaining all historical intermediate checkpoints inflates each parked conversation by hundreds of MiB even though follow-up turns almost exclusively resume from either the exact conversation end or the prompt boundary (including `[THINK]`/`[/THINK]` stripped follow-ups).

#### Fix
Add a strictly opt-in `--conversation-cache-ckpts N` CLI flag and `NCX_CONV_CACHE_CKPTS=N` env var (default `0` = legacy unlimited behavior, zero change for existing users). When `N > 0`, `ncx_select_park_ckpts()` retains at most `N` checkpoints per parked conversation, prioritizing:
1. Exact conversation end (`len`), reserving a slot for the synthesized end checkpoint if absent;
2. Prompt boundary checkpoint (preferring the `pre_tail` boundary before trailing `[THINK]`/`[/THINK]` tokens so stripped follow-ups still hit);
3. Newest remaining eligible checkpoints.

`ncx_park_restore()` is untouched.

#### Verification
- 5/5 standalone C++ unit tests (cap=0 legacy, cap=1 end-only, cap=3 priority, `[THINK]` stripped boundary preservation, exact byte-budget estimation).
- Live RTX 4070 12 GB GPU multi-chat A/B (`--conversation-cache-ckpts 3` vs `0`, 2 alternating 6-turn ~11.1K-token chats including a `[THINK]`-stripped follow-up):
  - Parked RAM per chat: `397.4 MiB` (12 ckpts) -> **`153.2 MiB`** (3 ckpts) (**`-244.2 MiB` / `-61.4%`**, `-488.2 MiB` across 2 slots, `-444.2 MiB` live process `VmRSS` delta; `~1.91 GiB` saved at 8 slots).
  - Park latency: `183.6 / 149.0 / 46.0 ms` -> **`58.2 / 59.9 / 12.1 ms`** (`2.5–3.8×` faster).
  - Restore latency: `34.4 / 26.1 ms` -> **`17.2 / 11.6 ms`** (`2.0–2.3×` faster); end-to-end restore turn `pp_ms` dropped `274.5 -> 167.5 ms` (exact end) and `146.9 -> 96.4 ms` (`[THINK]`-stripped).
  - Parity: **14/14 turns bit-for-bit identical greedy tokens** and **14/14 identical `reused` token counts** (`11,096` exact end + `11,081` `[THINK]`-stripped prompt boundary).

---

## Draft 5 — Issue to `V3sr/chonk.cpp`

- **Target repo:** `V3sr/chonk.cpp` (GitHub Issue)
- **Proposed title:** `Log a diagnostic warning when 12 GB GPUs silently fall back from streaming expert execution`

### Proposed Issue Body

#### Observation
On a 12 GB RTX 4070 serving `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE` at 128K context (`-ub 2048`), the compute buffer keeps an `816 MiB` copy of one expert bank as a fallback when streaming cannot run (e.g., mid-sized batches `~32–127` tokens or when host RAM pinning falls below all 28 layers). When streaming falls back or unpinned layers read from disk, there is currently no explicit stderr diagnostic alerting the operator that streaming was bypassed or that unpinned layers dropped prefill to `200–310 tok/s`.

#### Suggestion
Emit a single startup/first-fallback warning on stderr noting:
1. How many of the 28 expert layers were successfully pinned in RAM vs left unpinned; and
2. When a batch falls back from the streaming path to the full-bank copy buffer.

This would save 12 GB / 64 GB RAM users significant debugging time when desktop memory pressure silently degrades prefill by 3–4×.
