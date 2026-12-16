#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the relocated public ABI, independent of the selected GPU backend."""
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
# This pin is independent of the header, linker map and implementation.
ROSTER_SHA256 = "607faff10d30ff1c14c1189e99b837e1a78a8736f4e5419839076a6a07b2a464"
HEADERS = {"exec.h", "status.h", "host/PackageAdmission.hpp", "host/Crypto.hpp",
           "host/ExecutionAdmission.hpp"}
TOOLS = {"navatala_gpu_package", "navatala_gpu_binary_metadata.py"}
LIBRARY = "libnavatala_gpu_runtime.so"
ARCHIVE = "libnavatala_gpu_host.a"
TARGETS = {"navatala_gpu::runtime": "SHARED", "navatala_gpu::host": "STATIC"}

# Split retired identifiers so the public source projection contains no aliases.
RETIRED = (
    "navatala_" "sealed_", "NAVATALA_" "SEALED_", "Navatala" "Sealed",
    "GpuRuntime::" "Sealed", "admit" "SealedPackage", "sealed_" "admission.h",
    "sealed_" "community.h", "sealed_" "ffi.h", "NAVATALA_GPU_COMMUNITY_" "PACKAGE_TOOL",
    "gpu_runtime_" "community_package", "community_" "binary_metadata",
    "navatala_gpu::runtime_" "community", "navatala_gpu::sealed_" "community",
    "libnavatala_gpu_" "community.so", "libsealed_" "community.a",
)
PRIVATE = ("sealedEntry" "Authenticate", "executionEntry" "Authenticate", "Owner" "Pin",
           "compiledTrust" "Anchor", "Profiling" "Closure", "profiling" "Domain",
           "_profiling" "_", "typedRecord" "Digest", "Deployment" "Profile", "Trust" "Anchor")


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def exact(label, actual, expected):
    names = set(actual)
    require(names == expected and len(names) == len(actual),
            f"{label} mismatch: missing {sorted(expected - names)}, "
            f"extra {sorted(names - expected)}, duplicates {len(actual) - len(names)}")


def public_only(path, text):
    for token in RETIRED + PRIVATE:
        require(token not in text, f"Unexpected identifier {token} in {path}")


def roster():
    data = (ROOT / "ci/exports.txt").read_bytes()
    require(sha256(data).hexdigest() == ROSTER_SHA256, "Public ABI roster drift")
    names = data.decode("ascii").splitlines()
    require(len(names) == 47 and names == sorted(set(names)), "Invalid ABI roster")
    script = "{\n  global:\n" + "".join(f"    {name};\n" for name in names) + "  local: *;\n};\n"
    require((ROOT / "cmake/exec.map").read_text() == script, "Unexpected linker export map")
    return set(names)


def headers(prefix, expected):
    include = prefix / "include/navatala_gpu"
    exact("Public headers", [p.relative_to(include).as_posix()
                             for p in include.rglob("*") if p.is_file()], HEADERS)
    for name in HEADERS:
        path = include / name
        text = path.read_text()
        public_only(path, text)
        body = re.sub(r"/\*.*?\*/|//[^\n]*", " ", text, flags=re.S)
        declarations = re.findall(r"\b(navatala_\w+)\s*\(", body)
        exact(name, declarations, expected if name == "exec.h" else set())
        require(not re.search(r"#\s*define\s+navatala_", body), f"C alias in {name}")
        if name == "exec.h":
            declarations_only = re.sub(r"(?m)^[ \t]*#[^\n]*", "", body)
            exact("C function names", re.findall(r"\b([A-Za-z_]\w*)\s*\(", declarations_only),
                  expected)
            exact("C prototypes", re.findall(
                r"\bNavatalaErrorCode\s+(\w+)\s*\([^;{}]*\)\s*NAVATALA_GPU_EXEC_NOEXCEPT\s*;", body), expected)
            require(re.findall(r"(?m)^\s*#\s*define\s+NAVATALA_GPU_EXEC_ABI_VERSION\b(.*)$", body)
                    == [" 15"], "Unexpected execution ABI version")
            require("NavatalaGpuExecLifetime" in body and 'extern "C"' in body,
                    "Missing execution types or C linkage")
        elif name.startswith("host/"):
            ns = "Execution" if name.endswith("/ExecutionAdmission.hpp") else "ExecutionHost"
            require(re.search(rf"\bnamespace\s+GpuRuntime::{ns}\s*\{{", body),
                    f"Unexpected C++ namespace in {name}")
            if name.endswith("/PackageAdmission.hpp"):
                require(re.search(r"\bPackageAdmission\s+admitPackage\s*\(", body),
                        "Missing host admission declaration")


def tools(prefix, manifest):
    bindir = prefix / "bin"
    if not manifest:
        exact("Package tools", [p.name for p in bindir.glob("navatala_gpu_*") if p.is_file()], TOOLS)
    for name in TOOLS:
        path = bindir / name
        require(path.is_file() and path.stat().st_size, f"Missing tool {name}")
        public_only(path, path.read_text())
    tool = bindir / "navatala_gpu_package"
    require(os.access(tool, os.X_OK), "Package tool is not executable")
    require(re.search(r"(?m)^from navatala_gpu_binary_metadata import\b", tool.read_text()),
            "Package tool is not bound to the installed metadata module")


def cmake(prefix, libdir, library, host):
    package = libdir / "cmake/navatala_gpu"
    config = (package / "navatala_gpuConfig.cmake").read_text()
    targets = (package / "navatala_gpuTargets.cmake").read_text()
    fragments = sorted(package.glob("navatala_gpuTargets-*.cmake"))
    require(fragments, "Missing imported library locations")
    metadata = "\n".join([config, targets] + [path.read_text() for path in fragments])
    public_only(package, metadata)
    require(re.search(r'set_and_check\(\s*NAVATALA_GPU_PACKAGE_TOOL\s+'
                      r'"\$\{PACKAGE_PREFIX_DIR\}/bin/navatala_gpu_package"\s*\)', config)
            and "/bin/navatala_gpu_binary_metadata.py" in config
            and "/navatala_gpuTargets.cmake" in config,
            "Missing relocated package tool, metadata or target import")
    imported = re.findall(r"(?im)^\s*add_(?:library|executable)\s*\(\s*([^\s)]+)", metadata)
    exact("Imported targets", imported, set(TARGETS))
    for target, binary in (("navatala_gpu::runtime", library), ("navatala_gpu::host", host)):
        require(re.search(rf"add_library\({target}\s+{TARGETS[target]}\s+IMPORTED\)", targets),
                f"Wrong target kind for {target}")
        blocks = re.findall(rf"set_target_properties\({target}\s+PROPERTIES\s+(.*?)\n\s*\)",
                            metadata, re.S)
        locations = re.findall(r'IMPORTED_LOCATION(?:_\w+)?\s+"([^"]+)"', "\n".join(blocks))
        require(locations, f"No location for {target}")
        for location in locations:
            base = "$" + "{_IMPORT_PREFIX}/"
            require(location.startswith(base) and
                    (prefix / location[len(base):]).resolve(strict=True) == binary.resolve(strict=True),
                    f"Incorrect library for {target}: {location}")


def binaries(library, host, expected):
    def nm(binary, *flags):
        return subprocess.check_output(["nm", *flags, "--defined-only", binary], text=True)

    exported = nm(library, "-D", "--format=posix").splitlines()
    require(all(line.split()[1] == "T" for line in exported), "Non-function or weak dynamic export")
    exact("Dynamic C exports", [line.split()[0] for line in exported], expected)
    for binary in (library, host):
        defined = nm(binary, "-C")
        # Hidden loader types use the shared implementation namespace. Only
        # that internal namespace is permitted, never its host counterpart or
        # an old C name. Dynamic exports above are checked without filtering.
        # HIP also links the common code object reader into the host archive.
        internal = "GpuRuntime::" "Sealed::"
        inspected = (defined.replace(internal, "") if binary == library else
                     re.sub(internal + r"(?=(?:codeObjectEntry|inspectCodeObject|CodeObjectInspection|CodeObjectEntry)\b)",
                            "", defined))
        public_only(binary, inspected)
        # A local symbol hidden by the linker map still belongs to the artifact.
        c_names = re.findall(r"(?m)^[0-9a-fA-F]+\s+\w\s+(navatala_\w+)$", defined)
        exact(f"C definitions in {binary.name}", c_names, expected if binary == library else set())
        if binary == host:
            entries = re.findall(r"(?m)^[0-9a-fA-F]+ T GpuRuntime::ExecutionHost::admitPackage\(", defined)
            require(len(entries) == 1, "Expected exactly one public host admission entry")


def installed_files(manifest, prefix, libdir):
    # The prefix may already contain an independent legacy installation. Judge
    # newly installed files by the pre-relocation CMake manifest, not by walking
    # unrelated include, bin and lib directories.
    files = [Path(line) for line in manifest.read_text().splitlines()]
    roots = [p.parents[1] for p in files if p.parts[-2:] == ("bin", "navatala_gpu_package")]
    require(len(roots) == 1, "Missing package tool in install manifest")
    base = libdir.relative_to(prefix)
    package = base / "cmake/navatala_gpu"
    allowed = {Path("include/navatala_gpu") / name for name in HEADERS}
    allowed.update(Path("bin") / name for name in TOOLS)
    allowed.update({base / ARCHIVE, base / LIBRARY, Path("share/licenses/navatala_gpu/LICENSE"),
                    package / "navatala_gpuTargets.cmake", package / "navatala_gpuConfig.cmake",
                    package / "navatala_gpuConfigVersion.cmake"})
    paths = [p.relative_to(roots[0]) for p in files]
    for path in paths:
        if ((path.parent == base and re.fullmatch(re.escape(LIBRARY) + r"(?:\.\d+)+", path.name))
                or (path.parent == package and re.fullmatch(r"navatala_gpuTargets-[\w-]+\.cmake", path.name))):
            allowed.add(path)
        require((prefix / path).is_file(), f"Missing installed file {path}")
    exact("Installation", paths, allowed)


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: check_exports.py PREFIX [INSTALL_MANIFEST]")
    prefix = Path(sys.argv[1]).resolve(strict=True)
    expected = roster()
    headers(prefix, expected)
    manifest = Path(sys.argv[2]) if len(sys.argv) == 3 else None
    tools(prefix, manifest)
    libraries = list(prefix.rglob(LIBRARY))
    require(len(libraries) == 1, "Expected exactly one runtime library")
    library = libraries[0]
    host = library.parent / ARCHIVE
    require(host.is_file(), "Missing host archive")
    if manifest:
        installed_files(manifest, prefix, library.parent)
    cmake(prefix, library.parent, library, host)
    binaries(library, host, expected)
    print(f"Verified {len(expected)} execution ABI exports, host, headers, tools and CMake targets")


if __name__ == "__main__":
    main()
