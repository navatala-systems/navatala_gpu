# Changelog

All notable user-visible changes to `navatala_gpu` are recorded here. This
file follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-16

- Adds the standalone Community HIP and CUDA runtime and package tool.
  Keeps the general kernel library, Python package and ABI 6.
- The Community runtime's C interface is `<navatala_gpu/exec.h>`
  (`navatala_gpu_exec_*` functions, execution ABI 15), with status codes in
  `<navatala_gpu/status.h>`. Link the CMake targets `navatala_gpu::runtime`
  and `navatala_gpu::host`; the package tool is `navatala_gpu_package`. It
  installs into the same prefix as the ABI 6 `<navatala/navatala_ffi.h>`
  runtime, and one program can include both interfaces.
- Validates the runtime separately from the kernel library. This work was
  planned as 0.3.0, which was never released; it ships in 0.4.0.
- HIP: the matrix-core (MFMA) GEMM path runs only on GPUs with matrix
  cores (gfx908, gfx90a, gfx942, gfx950). Forcing it on other GPUs returns
  NOT_IMPLEMENTED instead of failing at kernel compile time.
- HIP: rocBLAS GEMM is used only when rocBLAS has Tensile kernels for the
  GPU architecture, checked before the first rocBLAS GEMM call. Without
  them, automatic dispatch uses the portable path and a forced vendor
  request returns NOT_IMPLEMENTED. Previously rocBLAS aborted the process.
  The check is implemented for Linux; on Windows, rocBLAS GEMM is not used.

## [0.2.0] - 2026-09-09

### Removed

- Retired the Metal, OpenCL and Vulkan GLSL sources and Vulkan SPIR-V artifact for
  `navatala_cfd_scalar_ldu_coupled_interface_add`. The older implementation
  used non-atomic read-modify-write and could lose contributions when multiple
  interface faces target the same cell. The corrected contract requires
  Float32 scatter accumulation, which the current Metal/Vulkan/OpenCL emitters do
  not support. Historical artifacts are not retained as a fallback.
- The generated manifest reports this operation unavailable on Metal, Vulkan
  and OpenCL; CUDA and HIP source implementations remain available. This is
  an operation-level retirement, not removal of those backend implementations
  or their source-build workflows. F32 kernel classification does not imply
  availability on every backend. See `docs/BACKENDS.md`.

## [0.1.6] — Pre-alpha (2026-07-09)

### Changed

- Included the Metal private-device-buffer size threshold in the public runtime
  projection.
- Supersedes `0.1.5`, which carried the other same-day Metal runtime updates
  but not this threshold commit.

## [0.1.5] — Pre-alpha (2026-07-09)

### Changed

- Updated the Metal runtime path with lower command-buffer synchronization
  churn, opt-in blit batching, and binary archive caching support.
- Fixed Metal runtime telemetry and batching lifetime accounting.
- Kept binary archive serialization opt-in on iOS/tvOS.

## [0.1.4] — Pre-alpha (2026-06-25)

### Changed

- Consolidated ROCm MFMA benchmark, dispatch, edge-tail, and fixture updates
  into the public release tree.
- Added Metal validation workflow scaffolding and sample validation fixtures.
- Renamed public collective-communication kernel buckets to the neutral
  `collectives` namespace.
- Removed raw ROCm profiler traces from public benchmark fixtures while
  retaining sanitized JSON, Markdown, and kernel-resource summaries.
- Removed internal task references from public release documentation and CI
  comments.

## [0.1.3] — Pre-alpha (2026-06-24)

### Changed

- HIP/gfx942 F16-input/F32-output MFMA GEMM dispatch now uses full-tile
  CTA64/CTA128 fast paths for aligned `NN`, `alpha=1`, `beta=0`,
  single-batch public wrapper calls.
- ROCm benchmark fixtures now include direct EDGE rows and a 30-iteration
  public-wrapper fast-path run on MI300X.
- Public wrapper timings for aligned MFMA GEMM now track direct full-tile
  kernels within measurement noise in the recorded MI300X fixture.

### Notes

- EDGE-capable CTA64/CTA128 kernels pass the sampled correctness rows, but
  unaligned-tail performance tuning remains active. CTA128_EDGE is not yet the
  default recommendation for unaligned large shapes.

## [0.1.2] — Pre-alpha (2026-06-23)

### Packaging

- Python package metadata now describes the package as
  "Multi-backend GPU kernels and Python bindings".
- Linux wheels are built with `cibuildwheel` inside the PyPA
  `manylinux_2_28` x86_64 image instead of building on the GitHub Ubuntu
  host and repairing to the host glibc baseline.
- The standalone source distribution path remains supported and continues to
  build the bundled public runtime in stub mode.

## [0.1.0] — Pre-alpha (2026-06-17)

The initial public developer-preview release. The package is pre-1.0; the
public surface — module names, C ABI symbols, file layout — may change in
any 0.x release until the first stable cut.

### Public surface

- Curated Python modules: `navatala_gpu.runtime`, `navatala_gpu.linalg`,
  `navatala_gpu.sparse`, `navatala_gpu.dataframe`, `navatala_gpu.graph`,
  `navatala_gpu.ml`, `navatala_gpu.cfd`. The `navatala_gpu.kernels` module
  is intentionally `internal` — see `docs/PUBLIC_PRIVATE_BOUNDARY.md`.
- C ABI: `navatala/navatala_ffi.h` is the single public C API surface.
- Five GPU backends: CUDA, HIP, OpenCL, Vulkan (GLSL compute + SPIR-V),
  Metal. Per-backend coverage is not uniform — see
  `docs/BACKEND_COVERAGE.md`.

### BREAKING — kernel symbol and filename rename

The C ABI symbol naming and on-disk kernel filenames moved to a uniform
`navatala_<module>_<op>_<dtype>` shape. There is no compatibility shim;
consumers that pinned old symbol names need to update.

The C ABI revision in `navatala/navatala_ffi.h` (`NAVATALA_GPU_FFI_ABI_VERSION`)
is bumped from `5` to `6` in lockstep with this rename. `pip`-installed
wheels will report `navatala_gpu.__abi_version__ == 6`.

Representative before/after pairs:

| Old C symbol | New C symbol |
| --- | --- |
| legacy dense GEMM symbol | `navatala_linalg_gemm_f32` |
| legacy Lanczos symbol | `navatala_sparse_lanczos_step_f32` |
| legacy KNN prediction symbol | `navatala_ml_knn_predict_f32` |
| legacy histogram symbol | `navatala_dataframe_histogram_i32` |
| legacy graph embedding symbol | `navatala_graph_spectral_embed_f32` |
| legacy CFD predictor symbol | `navatala_cfd_predictor_hby_a_f32` |
| legacy pressure-solver symbol | `navatala_cfd_poisson_pcg_f64` |
| legacy radius-search symbol | `navatala_cfd_radius_search_f32` |
| legacy top-k symbol | `navatala_dataframe_top_k_select_i32` |
| legacy eigen solver symbol | `navatala_linalg_jacobi_eigen_f64` |
| legacy AMG strength symbol | `navatala_sparse_strength_affinity_f32` |
| legacy clustering symbol | `navatala_ml_dbscan_fit_f32` |
| legacy k-means symbol | `navatala_ml_kmeans_plus_plus_init_f32` |
| legacy random generator symbol | `navatala_dataframe_uniform_lcg_f32` |
| legacy scan symbol | `navatala_dataframe_inclusive_scan_f64` |
| legacy norm symbol | `navatala_linalg_norm_f32` |
| legacy attention-softmax symbol | `navatala_ml_attention_softmax_f16` |
| legacy iterative-solver symbol | `navatala_sparse_cg_iterate_f32` |
| legacy PageRank symbol | `navatala_graph_pagerank_iter_f32` |
| legacy tree-prediction symbol | `navatala_ml_tree_predict_f32` |

Migration paths:

- **Python consumers** call the curated facades (`navatala_gpu.linalg.gemm(a, b)`);
  no symbol changes are visible at the Python surface.
- **C/C++ consumers** linking the FFI directly need to update symbol names
  in their wrapper layers. The mapping table above covers ~20 of the most
  reachable names; full coverage is in `kernels/manifest.json` (post-T2).

### Kernel file layout

- Kernel files now live under `kernels/<backend>/<module>/<op>_<dtype>.<ext>`
  (e.g., `kernels/cuda/linalg/gemm_f32.cu`). Previously they were a flat list
  under `kernels/<backend>/`.
- The host-side registry source is now `runtime/include/_registry.hpp` +
  `runtime/src/_registry.cpp` (previously used an internal registry filename).
  The safety-contracts source is
  `runtime/include/_safety_contracts.hpp` + `runtime/src/_safety_contracts.cpp`
  (previously used an internal safety-contract filename).

### Python package layout

- New private module `python/navatala_gpu/_meta.py` carries the manifest id
  and the public-symbol → public contract-id mapping for support diagnostics.
  Not part of the public API.
- `__version__ = "0.1.0"` and `__abi_version__ = 6` are exposed on the
  package surface. `__navatala_ffi_abi_version__` retained as a back-compat
  alias of `__abi_version__`.
- Smoke tests moved from the older manifest-output test folder to
  `python/tests/_manifest_driven/`.

### Documentation

- `docs/KERNELS.md`, `docs/PUBLIC_PRIVATE_BOUNDARY.md`, `docs/BACKEND_COVERAGE.md`,
  `docs/KERNEL_INDEX.md`, `docs/doxygen/kernel_catalog.dox`, and the
  top-level `README.md` reworked to lead with what the library does rather
  than where it came from. Provenance disclosure moved to a single
  `## Provenance` section in the README and a footnote in
  `PUBLIC_PRIVATE_BOUNDARY.md`.

### Contribution policy

- New `Regen-Manifest-Trailer:` git trailer required for commits touching
  `kernels/`, `python/navatala_gpu/`, or `bindings/`. Local hooks under
  `tools/install_hooks.sh`; authoritative enforcement is the
  `.github/workflows/regen-trailer.yml` workflow on every PR.
