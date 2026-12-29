# Standalone CUDA build from ncx-0244. Keep the legacy engine flags isolated.
cmake_minimum_required(VERSION 3.24)
set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architecture")
project(adastrata_ncx VERSION 0.1.96 LANGUAGES C CXX CUDA)
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$" OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "This Ada target requires x86-64 Linux")
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
get_filename_component(_engine_root "../.." ABSOLUTE)
set(_compat "${CMAKE_CURRENT_SOURCE_DIR}/compat")
set(NEMOCHONK_VERSION "${PROJECT_VERSION}")
include_directories(BEFORE "${_compat}/include")
set(_nc_core_srcs
  nc_cpu_mxfp4.cpp
  nc_kernels.cu
  nc_kquant_kernels.cu
  nc_engine.cu
)
# Isolate AVX2+FMA+F16C strictly to runtime-dispatched x86 TUs (never compile baseline TUs or sk_codecs.cpp unconditionally with AVX2)
list(APPEND _nc_core_srcs
  nc_cpu_mxfp4_avx2.cpp
  nc_sk_dispatch.cpp
  ${_compat}/src/quant/sk_codecs_base.cpp
  ${_compat}/src/quant/x86/sk_codecs_avx2.cpp
)

list(APPEND _nc_core_srcs ${_compat}/src/spec/suffix_drafter.cpp)
add_library(nemochonk_core STATIC ${_nc_core_srcs})
target_include_directories(nemochonk_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_engine_root}/include
  ${_engine_root}
  PRIVATE
  ${_compat}/src/quant
)
target_link_libraries(nemochonk_core PUBLIC
  CUDA::cudart
  CUDA::cublas
  Threads::Threads
)
target_compile_definitions(nemochonk_core PRIVATE NC_HAVE_AVX2_TU=1 STRATA_SK_X86_TIERS=1)
set_source_files_properties(nc_cpu_mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
set_source_files_properties(${_compat}/src/quant/sk_codecs_base.cpp PROPERTIES
                            COMPILE_OPTIONS "-O3;-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
set_source_files_properties(${_compat}/src/quant/x86/sk_codecs_avx2.cpp PROPERTIES
                            COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-ffp-contract=off")
target_compile_options(nemochonk_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${NEMOCHONK_PTXAS_VERBOSE}>>:--ptxas-options=-v>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)
set(_ncx_zd "${_engine_root}/third_party/zstd-dec")
add_library(ncx_zstd STATIC
  ${_ncx_zd}/common/debug.c ${_ncx_zd}/common/entropy_common.c ${_ncx_zd}/common/error_private.c
  ${_ncx_zd}/common/fse_decompress.c ${_ncx_zd}/common/xxhash.c ${_ncx_zd}/common/zstd_common.c
  ${_ncx_zd}/decompress/huf_decompress.c ${_ncx_zd}/decompress/zstd_ddict.c
  ${_ncx_zd}/decompress/zstd_decompress.c ${_ncx_zd}/decompress/zstd_decompress_block.c)
target_include_directories(ncx_zstd PUBLIC ${_ncx_zd} ${_ncx_zd}/common ${_ncx_zd}/decompress)
target_compile_definitions(ncx_zstd PRIVATE ZSTD_DISABLE_ASM=1)
add_executable(ncx ncx/ncx_main.cu ncx/ncx_peer.cu ncx/ncx_kernels.cu ncx/ncx_pack.cpp ncx/ncx_vision.cu ncx/ncx_vision_cpu.cpp ncx/ncx_vision_img.cpp)
target_include_directories(ncx PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${_engine_root}/third_party/stb)
target_link_libraries(ncx PRIVATE nemochonk_core ncx_zstd)
target_compile_options(ncx PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${NEMOCHONK_PTXAS_VERBOSE}>>:--ptxas-options=-v>)
target_compile_definitions(ncx PRIVATE NCX_VERSION="${NEMOCHONK_VERSION}")
option(NCX_FLEET_RPATH "ncx: DT_RPATH $ORIGIN:$ORIGIN/lib for the fleet tarball layout (release packages leave it off)" ON)
if(UNIX AND NOT APPLE AND NCX_FLEET_RPATH)
  target_link_options(ncx PRIVATE "LINKER:--disable-new-dtags" "LINKER:-rpath,$ORIGIN:$ORIGIN/lib")
endif()
set(_ncx_cpuexp_srcs ncx/ncx_cpu_expert.cpp)
list(APPEND _ncx_cpuexp_srcs ncx/ncx_cpu_expert_avx2.cpp ncx/ncx_cpu_expert_avx2q.cpp ncx/ncx_cpu_expert_avx512.cpp
     ncx/ncx_cpu_expert_avx512vnni.cpp ncx/ncx_cpu_expert_iq_avx2.cpp ncx/ncx_cpu_expert_iq_avx512.cpp)
add_library(ncx_cpuexp STATIC ${_ncx_cpuexp_srcs})
target_include_directories(ncx_cpuexp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${_engine_root}/include)
target_compile_features(ncx_cpuexp PUBLIC cxx_std_20)
target_link_libraries(ncx_cpuexp PUBLIC Threads::Threads)
target_compile_definitions(ncx_cpuexp PRIVATE NCX_CPUX_HAVE_X86=1)
include(CheckCXXSourceCompiles)
set(_ncx_saved_req_flags "${CMAKE_REQUIRED_FLAGS}")
set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
check_cxx_source_compiles([=[
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
static __m256i ncx_dot(__m256i a, __m256i b) {
  return _mm256_dpwssd_avx_epi32(_mm256_dpbusd_avx_epi32(a, a, b), a, b);
}
int main() {
  volatile int x = 1;
  return _mm256_extract_epi32(ncx_dot(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] NCX_CPUX_AVXVNNI_INTRINSICS)
set(CMAKE_REQUIRED_FLAGS "${_ncx_saved_req_flags}")
if(NCX_CPUX_AVXVNNI_INTRINSICS)
  target_compile_definitions(ncx_cpuexp PRIVATE NCX_CPUX_HAVE_AVXVNNI=1)
endif()
set_source_files_properties(ncx/ncx_cpu_expert_avx512vnni.cpp PROPERTIES
                            COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c;-mbmi2")
target_compile_options(ncx_cpuexp PRIVATE -O3)
set_source_files_properties(ncx/ncx_cpu_expert_avx2.cpp ncx/ncx_cpu_expert_avx2q.cpp ncx/ncx_cpu_expert_iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
set_source_files_properties(ncx/ncx_cpu_expert_avx512.cpp ncx/ncx_cpu_expert_iq_avx512.cpp PROPERTIES
                            COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c;-mbmi2")
target_link_libraries(ncx PRIVATE ncx_cpuexp)

option(NCX_BUILD_TESTS "Build ncx component tests" OFF)
if(NCX_BUILD_TESTS)
  add_library(ncx_vision STATIC ncx/ncx_vision.cu ncx/ncx_vision_cpu.cpp ncx/ncx_vision_img.cpp ncx/ncx_kernels.cu ncx/ncx_pack.cpp)
  target_include_directories(ncx_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${CMAKE_CURRENT_SOURCE_DIR} ${_engine_root}/include PRIVATE ${_engine_root}/third_party/stb)
  target_link_libraries(ncx_vision PUBLIC CUDA::cudart CUDA::cublas Threads::Threads ncx_zstd)
  target_compile_options(ncx_vision PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>)
  add_executable(ncx_vision_test ncx/ncx_vision_test.cpp)
  target_link_libraries(ncx_vision_test PRIVATE ncx_vision)
  add_executable(ncx_cpu_expert_test ncx/ncx_cpu_expert_test.cpp ncx/ncx_kernels.cu ncx/ncx_pack.cpp)
  target_include_directories(ncx_cpu_expert_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(ncx_cpu_expert_test PRIVATE ncx_cpuexp ncx_zstd CUDA::cudart)
  target_compile_options(ncx_cpu_expert_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
                         $<$<COMPILE_LANGUAGE:CXX>:-O2>)
endif()
