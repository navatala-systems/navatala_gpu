# Public / Private Boundary

`navatala_gpu` is a public developer-preview package. This page describes
exactly what ships in the published distribution.

## Included In This Public Package

- `runtime/`: the cross-platform C++ GPU runtime (CUDA / HIP / OpenCL / Vulkan / Metal).
- `runtime/include/navatala/`: the public C++ wrapper API over runtime
  resources, buffers, events, profiling, and selected portable operation
  facades.
- `kernels/{cuda,hip,opencl,vulkan,metal}/`: backend kernel sources, organized by domain.
- `kernels/manifest.json`: machine-readable kernel index — backend availability, dtypes, dispatch metadata.
- `runtime/include/navatala/_registry.hpp` + `runtime/src/internal/`: host-registry sources for runtime lookup and advanced integration.
- `python/`: Python package facade and nanobind extension scaffold.
- `orchestrator/`: Volume-of-Fluid pressure-projection orchestration example.
- `examples/`: small standalone examples.
- `docs/`: public API reference, backend coverage tables, kernel index, and the release checklist.
- `tools/`: release-hygiene utilities and the trailer-policy hook installer.

## Scope and feedback

The [Community runtime](../runtime/gpu_runtime/community/README.md) is
included. Applications provide their own solver kernels.
Report defects or request features through [Issues](../CONTRIBUTING.md).
We are not accepting pull requests or patches.

## Projection Boundary

The public tree is assembled from both authoritative runtime sources and
generated host-layer artifacts. Core runtime headers such as
`runtime/include/gpu_runtime.h` and `python/runtime/include/gpu_runtime.h` are
authoritative runtime API files and are not overwritten by generated
host-layer headers. Generated orchestrator headers and registry artifacts are
projected normally. This distinction is intentional: GPU hardware builds
exercise low-level runtime declarations more strictly than CPU-only packaging
checks, so the projection excludes core runtime headers while preserving the
generated orchestration layer.

## Maturity Label

This package should be described as a developer preview / alpha release until
the conformance suite, wrapper APIs, backend validation matrix, and selective
backend tuning work are complete.
