# Community GPU packages

A Community application takes a package directory, for example
`app --package ./out`. Keep the whole directory together. Its
`manifest.json`, `manifest.sha256` and native images are sufficient
for local admission. Updating a host library or GPU driver does not
require repackaging. Live execution still requires a compatible driver
and an exact device target.

Use trusted source, tools, callers and packages. The bundled checksum
detects accidental drift. Anyone replacing the whole directory can
replace its checksum too. To identify a specific build, supply an
independently retained manifest SHA-256. Report runs as
`mode=community uncertified`.

## Install one backend

Build from this directory on Linux with CMake 3.18+, C++17, OpenSSL 3,
nlohmann-json and one vendor SDK. Select a fresh build and install
directory for each backend. For HIP with ROCm 7.2.x use

```sh
cmake -S . -B /tmp/community-build -DNAVATALA_GPU_BACKEND=HIP \
  -DROCM_PATH=/opt/rocm -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/community-build -j 4
cmake --install /tmp/community-build --prefix "$HOME/.local"
```

For CUDA 13.0.x use `-DNAVATALA_GPU_BACKEND=CUDA -DCUDAToolkit_ROOT=/usr/local/cuda`.
The SDK link stub suffices for offline builds.

## Build and verify packages

Use Python 3 and a fresh output directory. In the build specification
set `packageId`, `architecture`, `laneWidth`, `projectionSha256` and
`modules`. See [the installed package fixture](tests/test_installed_package.py)
for a small working example. Every module declares its entry, source,
arguments, resource limits and any companion headers.

```sh
tool="$HOME/.local/bin/navatala_gpu_package"
"$tool" build hip/spec.json hip-out --compiler "$ROCM_PATH/bin/hipcc"
"$tool" verify --package hip-out

digest=$("$tool" build cuda/spec.json cuda-out --compiler "$CUDAToolkit_ROOT/bin/nvcc" \
    --cuobjdump "$CUDAToolkit_ROOT/bin/cuobjdump" --architecture sm_86)
"$tool" verify --package cuda-out --architecture sm_86 --manifest-sha256 "$digest"
```

CUDA uses 32 lanes for standard `sm_70` and later targets supported by
the compiler and the one-byte ELF encoding. Accelerated and family-specific
variants are excluded. Use `--architecture` for offline inspection or
`--ordinal` for live device parameter inspection. The tool emits one
`.cubin` per module. HIP uses 64 lanes on supported `gfx9` targets and
32 on supported `gfx10`, `gfx11` and `gfx12` targets. Include explicit
feature settings such as `gfx942:sramecc+:xnack-` where supported.
Unspecified feature bits are refused. Each HIP image uses the module ID
and `.co` suffix. The verifier also accepts the exact `.hsaco` suffix.
Rebuild earlier packages for this directory format.

## Application integration

```cmake
find_package(navatala_gpu 0.4 CONFIG REQUIRED COMPONENTS community)
target_link_libraries(app PRIVATE navatala_gpu::runtime navatala_gpu::host)
```

The runtime target links `libnavatala_gpu_runtime.so`. The host target links
`libnavatala_gpu_host.a` and provides the C++ headers under `navatala_gpu/host/`.
Both targets publish `NAVATALA_GPU_COMMUNITY=1`. The runtime also
publishes `NAVATALA_GPU_COMMUNITY_HIP=1` or `NAVATALA_GPU_COMMUNITY_CUDA=1`.
CMake exposes the installed tool as `NAVATALA_GPU_PACKAGE_TOOL`.

1. Parse `--package DIR` as in [the consumer probe](tests/consumer/main.cpp).
   Include `<navatala_gpu/host/PackageAdmission.hpp>` and call
   `GpuRuntime::ExecutionHost::admitPackage(directory)`. Optional second
   and third arguments supply the expected architecture and manifest digest.
   On failure, stop and report `result.refusal`.
2. Keep `*result.package` alive while using its data. It owns the verified
   image bytes in `images` by module ID, the parsed `typed` manifest and
   the admission. Load those bytes directly without reopening paths.
3. Include `<navatala_gpu/exec.h>` from C or C++. The header defines
   `NAVATALA_GPU_EXEC_ABI_VERSION` as 15. Construct
   `NavatalaGpuExecManifest` from the checked fields and modules. Set
   `NavatalaGpuExecCommunityAuthority.manifest_sha256`, `architecture`,
   `compile_flags` and `compile_flag_count` from `manifestSha256`,
   `architecture` and `compilerFlags`. The C entry points trust this
   in-process translation. The five admission calls take no lists
   of host libraries. The C interface exports 47 functions.
4. For both launch and graph receipts require version
   `1 | NAVATALA_GPU_EXEC_COMMUNITY_RECEIPT_BIT` and `authority_sha256`
   equal to the admitted manifest digest. See [the replay test](tests/device/replay.cpp).

## Offline CI

Run with the selected SDK, Python 3, binutils and the development dependencies
above. Each fresh directory holds a build, device-free driver tests, a
relocated install and a downstream consumer. The compiler matrix builds
real images and tests package admission without device execution.

```sh
ROCM_PATH=/opt/rocm bash ci/check.sh HIP /tmp/check-hip
CUDAToolkit_ROOT=/usr/local/cuda bash ci/check.sh CUDA /tmp/check-cuda
```

For a classic ABI 6 installation, also run the coexistence gate in a
fresh directory. Supply the build of a classic-only library. A library
that already provides execution symbols would make dynamic dispatch
depend on link order. The gate installs the two packages in both orders
and builds C11 and C++17 consumers. On a CUDA builder without a driver,
pass `--cuda-stubs` with the directory containing the SDK link stub.

```sh
python3 -B ci/test_coexistence.py --legacy-build "$CLASSIC_BUILD" \
  --exec-build "$EXEC_BUILD" --work-dir "$FRESH_DIRECTORY"
```
