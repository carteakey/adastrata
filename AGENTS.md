# AGENTS.md (`carteakey/adastrata`)

Fork-specific agent rules for **adastrata**, the consolidated Linux CUDA Ada Lovelace (`sm_89`) fork serving L3MS on RTX 4070 12 GB + i5-12600K + 64 GB DDR5.

Upstream lineage and attribution:
- Base cut: [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata) (`v0.2.20-poly.12`, commit `3649b66fa`, core `strata 0.1.66`), pruned of Metal and SYCL. Upstream documentation lives in [`UPSTREAM_README.md`](UPSTREAM_README.md).
- NemoChonk CUDA target: isolated from [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.44`, commit `464a7bde8`, `ncx 0.1.96`) under `engine/src/nemochonk/`.
- Deployment, model paths, GPU scheduling, serving JSON, benchmark harnesses, and raw measurements live in [`carteakey/l3ms`](https://github.com/carteakey/l3ms), not here.

## Read first

- Fork overview and build commands: [`README.md`](README.md)
- Patch inventory, activation rules, measured limits, and rollback tags: [`docs/ADA_FIXES.md`](docs/ADA_FIXES.md)
- Maintenance architecture, upstream tracking, and execution plan: [`docs/ADA_MAINTENANCE.md`](docs/ADA_MAINTENANCE.md)
- Hardware compatibility profiles: [`profiles/rtx4070-12gb/`](profiles/rtx4070-12gb/)

## Branch and upstream policy

- Keep two active GitHub branches: `polystrata-lean` (stable default baseline for Qwen3.8 and Inkling) and `develop` (three-target integration branch). Preserve retired tips under `archive/2026-12-29/*`.
- Track both upstreams via local remote-tracking refs only (`upstream/main` for PolyStrata, `strata-upstream/main` for Strata) using [`tools/upstream-baselines.json`](tools/upstream-baselines.json). Never wholesale-merge or rebase upstream onto `polystrata-lean` or `develop`.
- Intake order: (1) runtime switches tested without a rebuild; (2) isolated Ada `sm_89` CUDA/CPU ports on a candidate branch; (3) deliberate clean cut only when upstream ships verified `sm_89` wins.
- Keep Metal (`engine/metal/`), SYCL (`engine/sycl/`), ROCm tuning headers, and desktop app churn out of this fork.

## Build, profile, and audit commands

```bash
# Sync both upstream tracking refs (never touches working tree or GitHub branches)
tools/sync-upstream.sh

# Rank upstream commits and new runtime env switches against pinned baselines
tools/audit-upstream.sh

# Verify local patch coverage on HEAD and scan upstreams for overlap hints
tools/check-patches.sh

# Build all three sm_89 binaries (strata, strata-poly, strata-nemochonk)
export PATH="/opt/cuda/bin:$PATH"
JOBS=4 NCX_BUILD_TESTS=ON tools/build-ada.sh

# Validate control JSON and prepare isolated benchmark arms
python3 tools/ada_profile.py <profile> "$CONTROL_JSON"
python3 tools/ada_profile.py <profile> "$CONTROL_JSON" --arm /tmp/<arm-name> --candidate

# Run fork tool unit tests
python3 -m unittest discover -s tools -p 'test_ada_profile.py'
python3 -m unittest discover -s tools -p 'test_upstream_tools.py'
```

## Verification and quality rules

- Grep and `tools/check-patches.sh` upstream status are hints only. Verify actual boot, PCIe probe, or cancellation behavior on the target hardware before retiring any patch in `docs/ADA_FIXES.md`.
- Keep new engine optimizations opt-in by default until paired speed benchmarks and the L3MS teacher-forced full-vocabulary quality gate pass.
- Build with `JOBS=4` (or `-j6` max) while a model may be resident to avoid `nvcc` OOM (`rc 139`).
- Never commit local model paths, API keys, host-specific logs, or unverified speed claims.
