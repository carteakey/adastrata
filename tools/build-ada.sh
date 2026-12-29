#!/usr/bin/env bash
# Out-of-source Release builds for the RTX 4070.
set -euo pipefail
cd "$(dirname "$0")/.."
args=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89)
cmake -S engine -B build "${args[@]}" -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_POLY=ON -DSTRATA_BUILD_TESTS=OFF
cmake -S engine/src/nemochonk -B build-ncx "${args[@]}" \
  -DNCX_BUILD_TESTS="${NCX_BUILD_TESTS:-OFF}"
cmake --build build-ncx --parallel "${JOBS:-4}"
cmake -E create_symlink ncx build-ncx/strata-nemochonk
cmake --build build --target strata strata-poly --parallel "${JOBS:-4}"
