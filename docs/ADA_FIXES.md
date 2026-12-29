# What adastrata fixes on the RTX 4070

Audited 2026-12-29 on Linux, RTX 4070 12 GB (sm_89), i5-12600K and 64 GB DDR5. This inventory covers fork changes since PolyStrata [`3649b66fa`](https://github.com/carteakey/adastrata/commit/3649b66fa5ac447fc996ffabb2acd4f620c513a4) and the selected NemoChonk ports since Strata v0.2.44 [`464a7bde8`](https://github.com/carteakey/adastrata/commit/464a7bde8c67caf98a65a971fa8bc9856720941c). It excludes fixes already in those upstream releases.

| Source | What you get |
|---|---|
| `polystrata-lean` at [`d0dfb7d29`](https://github.com/carteakey/adastrata/commit/d0dfb7d299c7f0b5db4d3fd9f1ce3e461b51c43b) | Default branch. Qwen3.8 and Inkling with the original lean patches. |
| `develop` at [`51453507a`](https://github.com/carteakey/adastrata/commit/51453507ae707c8dff919f145b10c39aa03a2f18) | Both lean engines, the separate NemoChonk engine, and a retry for Inkling's PCIe probe. The last engine change is [`bff707d4d`](https://github.com/carteakey/adastrata/commit/bff707d4d3b20f7b2a659f0b4e8c154c2a53688f). |
| [Archive tags](#rollback-and-archives) | Reproducible older builds and experiments. The daily NemoChonk control and binary still come from the archived vision line. |

Building develop does not switch the serving stack automatically. On 2026-12-29 both `inkling-2-mini` (`vendor/adastrata-releases/<sha256>/strata-poly`, `bff707d4d`, `logs/results/inkling-adastrata-qualify-20261229/`) and `nemochonk-95b-a7b-iq3s-vision` (`vendor/adastrata-releases/<sha256>/strata-nemochonk`, `e48a72cf4`, `--conversation-cache-ckpts 3`, paired `vendor/strata-ncx-0244` Python control, `logs/results/nemo-adastrata-qualify-20261229/`) completed independent qualification and were promoted to live serving, while their previous binaries (`vendor/polystrata-lean/build/strata-poly` and `vendor/strata-ncx-0244/build-ada/strata-nemochonk`) remain untouched for rollback. Qwen3.8, Qwen4, and Glimmer remain on their existing serving binaries.

## Qualification safeguards

L3MS stages verified binaries by SHA-256 outside the integration build tree. Rebuilding a target leaves both deployment and rollback artifacts intact. Four of six original Inkling controls were below the PCIe threshold. The retry improved cold starts. The measurements do not establish a warm throughput gain.

The original NemoChonk run requested unsupported `fp16`, leaving KV selection automatic. In `logs/results/nemo-independent-20261229/`, the previous serving revision `3f4f6c064` with only the logit exporter and the pinned `e48a72cf4` binary agreed at all 1,024 positions with explicit `q8_0` KV. Full-vocabulary mean KLD rounded to 0.000000, matching the repeat. The subsequent source fix rejects invalid or missing `--kv` values outside manifest inspection and reports full-logit write and close failures. This change needs a fresh qualification before deployment.

## Qwen3.8 and Inkling on both branches

| Change | When it applies | How to check it |
|---|---|---|
| External Q8_0 PLE shard [`141a54a29`](https://github.com/carteakey/adastrata/commit/141a54a292d04a7cbac53585add42760d5c38213) | Qwen3.8 can memory-map its 54.4 GB embedding table from NVMe. [Split validation](../engine/include/strata/artifact/gguf_reader.hpp) recognizes a shard containing only `per_layer_token_embd.weight`. The [native loader](../engine/src/core/native_dense.cpp) handles it separately. Ordinary model shards still require matching split metadata. | Load the native model with `--ple-gguf`. Check the startup log for the separate PLE file. Keep mmap enabled and avoid locking the table into RAM. |
| PCIe warmup [`141a54a29`](https://github.com/carteakey/adastrata/commit/141a54a292d04a7cbac53585add42760d5c38213) | The [Strata bandwidth probe](../engine/src/program/generate.cpp) sends four warmup copies before timing. A cold link can otherwise make automatic tuning underestimate bandwidth. | Check the probe line when using automatic selection. The tested Qwen3.8 profile sets an explicit PCIe fraction and did not report this probe. |
| Block drafting with partial expert residency [`67048a33f`](https://github.com/carteakey/adastrata/commit/67048a33f6f029ddf43b032d5d7f260e64f318f9) | With `STRATA_FORCE_BLOCK_DRAFT=1`, [PolyStrata](../engine/src/poly/engine.hpp) can use block guesses when some experts reside in host RAM. A compatible drafter is still required. | Check that DFlash 2 is active for Inkling. Unset the switch to restore the upstream eligibility check. Keep `STRATA_POLY_ASYNC_RETURN=0` for the tested Inkling profile. |
| Lean build [`be488820f`](https://github.com/carteakey/adastrata/commit/be488820fd867a2ae353095818b1c804f6f08ff0) | Removes Metal, SYCL and unused platform setup paths from this cut. | Inspect the device code with `cuobjdump --list-elf`. All three tested binaries contained only sm_89. |

**Refresh check for external PLE.** A build can accept `--ple-gguf` and still reject the extra shard before loading it. The clean Strata v0.2.32 trial failed split validation on shard 3 of 3. Test an actual load before retiring either half of the patch. The earlier 4070 tests also recorded a drop of about 15 tokens/s when an idle link lowered the automatic PCIe fraction.

## Inkling on develop

[PolyStrata's expert swap limit](../engine/src/poly/engine.cpp) depends on measured host-to-device bandwidth. Two unpatched starts reported 3.4 GB/s and chose 9 swaps even though the link had reached about 25 GB/s before launch. A warm start chose 64. The initial check alone cannot predict what the engine sees later.

[`bff707d4d`](https://github.com/carteakey/adastrata/commit/bff707d4d3b20f7b2a659f0b4e8c154c2a53688f) keeps the original four transfers. If the best timed copy stays below 20 GB/s, the probe retries for up to 1.5 seconds. It uses the actual peak even on a persistently slow host. This runs when automatic swap selection probes a partially cached model with stack trimming enabled and expert updates allowed. It is independent of the Qwen3.8 warmup.

| Isolated probe after six idle seconds | Original | With retry |
|---|---:|---:|
| First pair | 3.34 GB/s | 24.80 GB/s in 274 ms |
| Second pair | 3.35 GB/s | 24.36 GB/s in 170 ms |

Both patched probes initially measured 3.3 GB/s. This confirms recovery from a cold link. The separate model runs measured 124.15 tokens/s on the patch and 124.52 on the valid live control. The other control failed the link check. The test establishes no steady decode speedup.

## NemoChonk on develop

[`423cf3cf5`](https://github.com/carteakey/adastrata/commit/423cf3cf50af96f801cd21ad18833c2a8b3af0cf) imports the CUDA engine from [`3f4f6c064`](https://github.com/carteakey/adastrata/commit/3f4f6c0646f56ebc2471355a9664f97252bed416) into a [separate build](../engine/src/nemochonk/CMakeLists.txt). The source commits below belong to the archived ncx history. Their code came over in that import. The later image patch is a separate commit so it can be reverted independently.

| Source | What changed | Scope |
|---|---|---|
| [`6579148ab`](https://github.com/carteakey/adastrata/commit/6579148ab5b3f78cc6e192a69d6ed2c33b924022) | [CPU IQ experts](../engine/src/nemochonk/ncx/ncx_cpu_expert_iq_avx2.cpp) use AVX-VNNI where available and reuse Q8_K preparation. | CPU path with compiler and runtime dispatch. The IQ self-test passed with one and eight threads. |
| [`719f18b87`](https://github.com/carteakey/adastrata/commit/719f18b87ad7171cf5c6a04dc56fd0fcfcb7b0ab) and [`b861794ce`](https://github.com/carteakey/adastrata/commit/b861794ce5e9ff8f5d951c7dc4911d530bc04a4b) | [GPU IQ experts](../engine/src/nemochonk/ncx/ncx_iq_experts.cuh) skip zero-input lanes in W2 and unroll W1 accumulator access to avoid dynamic indexing. | Kernel changes. Their individual speed contributions were not measured in the integration run. |
| [`f8c7d5c8a`](https://github.com/carteakey/adastrata/commit/f8c7d5c8ae429b7ca34c00c2cbc3fcd9843b817f) | The [ncx link probe](../engine/src/nemochonk/ncx/ncx_main.cu) retries during PCIe wakeup before deciding whether to use CPU experts. | Uses the architecture's CPU offload cutoff and a 1.5 second retry budget. It has its own policy, separate from Inkling's 20 GB/s threshold. |
| [`3f4f6c064`](https://github.com/carteakey/adastrata/commit/3f4f6c0646f56ebc2471355a9664f97252bed416) | [Vision serving](../engine/src/nemochonk/ncx/ncx_serve.inc) can borrow GPU memory, cache image embeddings, use fast image prefill and keep DMTP-5 drafting on image turns. It clears image state if the KV cache cannot grow. | `NCX_VISION_BORROW=0`, `NCX_IMG_CACHE_MIB=0` and `NCX_IMG_PP=0` independently disable borrowing, caching and fast image prefill. |
| [`d65c59f33`](https://github.com/carteakey/adastrata/commit/d65c59f33e5fc80897f52490a490fc40d3ffc171) from [`5a3b8b8c8`](https://github.com/carteakey/adastrata/commit/5a3b8b8c850b10e4cdcb0ed6721fdb2a77a640c0) | Checks STOP between images, cleans up prefill state and restores the image cursor if a batch is interrupted. | Cancellation handling is active. Image super-batching requires `NCX_IMG_SUPER=1`, enabled `NCX_IMG_PP` and `NCX_SERVE_SUPER`, and a prefill longer than the chunk limit. It stayed off in the integration tests. |
| [`7bde81d64`](https://github.com/carteakey/adastrata/commit/7bde81d64) (from L3MS `0eea954` / night-shift `44a6106`) | Opt-in conversation-cache checkpoint retention cap (`--conversation-cache-ckpts N` / `NCX_CONV_CACHE_CKPTS=N`) in `ncx_main.cu` and `ncx_serve.inc`. | Strictly opt-in (default `0` preserves original `ncx-0244` behavior and untouched `ncx_park_restore()`). Offline C++ tests (5/5), `sm_89` CUDA build + IQ self-test, and live RTX 4070 GPU multi-chat A/B (`logs/results/ncx-conv-ckpts-20261229/`) all passed: `cap=3` cut parked RAM `-244.2 MiB/chat` (`397.4 -> 153.2 MiB`, `-61.4%`; `-444.2 MiB` live RSS delta across 2 chats), sped up park `2.5–3.8×` and restore `2.0–2.3×`, and kept 14/14 bit-exact tokens + `[THINK]`-stripped reuse (`11,081` tokens). |

**Required control package.** The tool-result image marker fix [`dc2dbe2d1`](https://github.com/carteakey/adastrata/commit/dc2dbe2d1e460ab3f66fc36e41db544b6c3e411f) changes the Python dialect and chat template. It lives in the archived `ncx-0244` control package. The CUDA import does not include those files. Keep the matching control, template and tokenizer with the engine.

## Build and profile safeguards

- [`bd6a31c8d`](https://github.com/carteakey/adastrata/commit/bd6a31c8d807136974da9f59ae489ef070090695) adds [one build command](../tools/build-ada.sh) with separate CMake configurations. The [compatibility files](../engine/src/nemochonk/compat) isolate newer ncx dependencies from the lean engines.
- [`1333c7de6`](https://github.com/carteakey/adastrata/commit/1333c7de65bf6b1adbb1a8ac1f6523847844c900) adds [five profile rules](../profiles/rtx4070-12gb) and a [checker](../tools/ada_profile.py). It validates selected fields, prepares separate logs and copies writable expert profiles for comparisons. It rejects candidate swaps for external packages. The hardware JSON describes the target. It does not detect a GPU.
- The NemoChonk `memory` experiment sets `NCX_TMAX=512` and `NCX_SCRATCH_MAX=64` only when explicitly requested. Its separate sampled test improved from 72.60 to 74.56 tokens/s. It did not improve long-prompt latency. Leave it off when comparing engine builds.
- The zero-compile NemoChonk `NCX_SPEC_MTPGATE=0` override (`logs/results/ncx-mtpgate0-20261229/`) lifts 12 GB sampled DMTP-5 usage from 8–13% to 52.1% with 15/15 exact response hashes, but gains only +1.1% on daily `top_p=1.0, min_p=0.005` sampling (72.60 vs 71.97/71.58 tok/s) because extra 12 GB PCIe expert misses nearly offset the accepted tokens; it gains +5.0% under tighter `top_p=0.95, top_k=20` sampling (77.36 vs 72.97/74.37 tok/s). Keep upstream `spec_gate_sampled=1.0` as the 12 GB default.
- The Qwen4 rule rejects `--pcie-frac`, `STRATA_NV8211=1` and `STRATA_PCIE_FAST_LINK=1`. These are compatibility checks for the external package.

## What passed and what remains open

The L3MS integration report at local commit `99e0f97` is under `logs/results/adastrata-integration-20261229/`. The memory trial is under `logs/results/nemo-4070-20261229/`. These reports describe the tested 4070 installation.

- **Qwen3.8 (held on `polystrata-lean`, `logs/results/qwen38-adastrata-qualify-20261229/`):** Recalled the key at 19,803 tokens with identical geometry (`2,619` expert slots, `108 MiB` min free VRAM, `43.8K rows/s` PLE). The tight repeat bracket (`70.77 / 71.06` live controls vs `68.09` candidate; zero `strata` source diff on `develop`) gives no reason to move serving until a Qwen3.8 patch lands on `develop`.
- **Inkling (PROMOTED 2026-12-29, `logs/results/inkling-adastrata-qualify-20261229/`):** Recalled the key at 20,697 tokens, passed 79-flag CLI parity and `ada_profile.py`, and passed the full-vocabulary quality gate (`poly_logits_dump`, `--loop-bf16`, `1,024` positions, 200,058 vocab: KLD `0.002713` / `0.003704` vs live `polystrata-lean` noise floor `0.004202`, next-token `70.70%` / `70.51%` vs `70.41%` / `70.51%`). In the follow-up private-router bracket, both live `polystrata-lean` controls fell to cold PCIe links (`3.3 GB/s -> 9 swaps`, `111.73 tok/s`; `6.7 GB/s -> 17 swaps`, `117.60 tok/s`) while `develop` (`bff707d4d`) recovered `24.6 GB/s -> 63 swaps` and decoded at `122.60 tok/s`. Promoted `inkling-2-mini` to `vendor/adastrata-releases/<sha256>/strata-poly`; rollback restores `vendor/polystrata-lean/build/strata-poly` in `polystrata-inkling2-iq3s-256k.json`.
- **NemoChonk (PROMOTED 2026-12-29, `logs/results/nemo-adastrata-qualify-20261229/`):** Averaged 78.66 tokens/s between controls at 78.81 and 78.58 with 14/14 exact hashes. **GPU-borrowed vision `STOP` cancellation passed (`logs/results/nemo-stop-gpu-20261229/`):** 4/4 encodes on `GPU-borrowed` (0 CPU fallbacks), mid-3-image and mid-prefill `STOP` recovered 8/8 exact text and 8/8 exact image tokens. **`--conversation-cache-ckpts 3` GPU A/B passed (`logs/results/ncx-conv-ckpts-20261229/`):** `-244.2 MiB/chat` (`-61.4%`) parked RAM, 2.0–3.8× faster park/restore, 14/14 bit-exact turns including `[THINK]`-stripped reuse. **Full-vocabulary (262,144-token) quality gate + ablations passed (`logs/results/nemo-adastrata-qualify-20261229/`):** `develop` (`e48a72cf4`) measured KLD `0.002378` vs the candidate’s automatic KV mode (`5.5×` below `0.013`, deterministic `0.000000` floor), ablations `NCX_IQ_GROUPED=0` (`0.002223`) and `NCX_EXP_I8=0` (`0.002378`), and `4,094/4,094` exact live-binary parity (`0.000000` KLD, `0.000000` max abs logp). Promoted `nemochonk-95b-a7b-iq3s-vision` to `vendor/adastrata-releases/<sha256>/strata-nemochonk` + `--conversation-cache-ckpts 3` with paired `vendor/strata-ncx-0244` Python control.
- **Quality:** Both Inkling and NemoChonk full-vocabulary quality gates are now closed and promoted. Qwen3.8 stays on `vendor/polystrata-lean/build/strata` until a Qwen3.8 patch lands on `develop`.

## Rollback and archives

Use the [archive instructions](../README.md#archived-branches) to recover a tag in a separate worktree. Restore the previous executable, Python control and serving JSON together. Preserve the original expert profile.

| Tag | Status | What it preserves |
|---|---|---|
| `archive/2026-12-29/ncx-0244` | In `develop` (rollback tag) | Daily vision build (`3f4f6c064`); source imported into `develop` |
| `archive/2026-12-29/ncx-0244-11861` | In `develop` (rollback tag) | Image `STOP` cancellation and opt-in `NCX_IMG_SUPER=1` (`5a3b8b8c8`), ported as `d65c59f33` |
| `archive/2026-12-29/local/nc-iq3s-fast-cpu` | In `develop` (rollback tag) | AVX-VNNI CPU IQ and W1/W2 GPU IQ paths (`a517c25b4`), carried via `ncx-0244` |
| `archive/2026-12-29/ncx-0242-topk`, `ncx` | Rollback only | Exact served text fallback (`533453778`) and older v0.2.42 vision line (`31c271293`) |
| `archive/2026-12-29/bench-ncx-11742` | Rejected | Two-slot experiment (`3632e8432`); lost prefix reuse and stayed out of `develop` |
| `archive/2026-12-29/nemochonk-engine`, `local/nc-mxfp4-cand` | Superseded | Earlier `nc_*` MXFP4 engine import (`688ffeeb1`) and Dec 18–20 MXFP4 experiments (`69a23afa3`) |
| `archive/2026-12-29/local/poly16-force-block-draft` | Rejected | PolyStrata `poly.16-rc.2` trial (`21acc31d9`); failed to boot on 12 GB (`--vram-pool` sizing) |
| `archive/2026-12-29/local/v0.2.32-external-ple` | Rejected | Strata `v0.2.32` (`0.1.81`) trial (`c902512a6`); -30% decode and +5 GB host RAM on Qwen3.8 |
| `archive/2026-12-29/local/v0.1.30-thp` | Superseded | Earlier v0.1.30 huge-page test (`69171c0db`) |
| `cand/2026-12-29/ncx-vision-retry` | Not carried (resident GPU) | Strata `431060661` allocation-only port `7499489cf`. The 1288 × 728 image still failed after six attempts. One BF16 head needed 415.7 MiB with 279.4 MiB free. Keep daily borrowed vision. Revisit with more resident headroom. Evidence in `logs/results/ncx-vision-retry-20261229/`. |
| `cand/2026-12-29/ncx-kv-stream` | Not carried (128K `q8_0`) | Opt-in port of Strata `48e66ea35` (`--kv-resident 8192`, `cc31959af`). Measured 2026-12-29 (`logs/results/ncx-kv-stream-20261229/`): 78.28 tok/s vs 78.89/78.17 controls, 14/14 hashes exact, 313 vs 151–167 MiB min free VRAM, but -35 hot slots (2,815 vs 2,850) and +31% slower 18K prefill (12.27 s vs 9.27/9.44 s) due to PCIe contention vs stock elastic KV. Revisit only for >128K or BF16 KV. |

When refreshing an engine, compare its source against the relevant row. Verify the behavior before dropping a patch. Record the replacement commit, activation settings and test result here.
