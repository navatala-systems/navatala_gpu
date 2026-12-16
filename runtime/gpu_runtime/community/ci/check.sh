#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from the extracted Community tree using only the selected vendor SDK.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
backend=${1:?expected HIP or CUDA}
work=${2:?expected fresh working directory}
mkdir "$work"
work=$(cd "$work" && pwd)
case "$backend" in
    HIP) args=(-DROCM_PATH="${ROCM_PATH:-/opt/rocm}");;
    CUDA) args=(-DCUDAToolkit_ROOT="${CUDAToolkit_ROOT:-/usr/local/cuda}");;
    *) exit 2;;
esac
cmake -S "$root" -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    -DNAVATALA_GPU_BACKEND="$backend" -DCMAKE_INSTALL_LIBDIR=lib "${args[@]}"
cmake --build "$work/build" -j "${BUILD_JOBS:-4}"
# The toolkit's link stub supplies the SONAME on a builder without a device.
# Never add this search path to a package, installed binary or non-test process.
driver=$(sed -n 's/^community_.*_driver:FILEPATH=//p' "$work/build/CMakeCache.txt")
if [[ "$backend" == CUDA && "$driver" == */stubs/libcuda.so ]]; then
    mkdir "$work/link-only"
    ln -s "$driver" "$work/link-only/libcuda.so.1"
    driver_dir="$work/link-only"
else
    driver_dir="$(dirname "$driver")"
fi
export LD_LIBRARY_PATH="$driver_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ctest --test-dir "$work/build" --output-on-failure --no-tests=error
cmake --install "$work/build" --prefix "$work/install"
mv "$work/install" "$work/relocated"
python3 -B "$root/ci/check_exports.py" "$work/relocated" "$work/build/install_manifest.txt"
tool="$work/relocated/bin/navatala_gpu_package"
sdk=${ROCM_PATH:-/opt/rocm}
if [[ "$backend" == CUDA ]]; then sdk=${CUDAToolkit_ROOT:-/usr/local/cuda}; fi
cmake -DEXPECT_PACKAGE_TOOL="$tool" -S "$root/tests/consumer" -B "$work/consumer" -DEXPECT_BACKEND="$backend" \
    "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,$driver_dir" -Dnavatala_gpu_DIR="$work/relocated/lib/cmake/navatala_gpu"
cmake --build "$work/consumer" -j 2
"$work/consumer/consumer"
python3 -B "$root/tests/test_installed_package.py" "$tool" "$backend" "$sdk" "$work/consumer/consumer"
echo "Verified installed $backend Community package"
