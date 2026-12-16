#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build and link consumers against both actual runtime co-install orders on Linux."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys


# The published ABI 6 header. Both installation orders must preserve its bytes.
LEGACY_HEADER_SHA256 = "8dfb66ffc2e2f278ef2eb1ce3cefccab96b13ff03eddb2642be3b74d08466f5b"
LEGACY_SYMBOLS = {
    "navatala_get_release_version", "navatala_float_to_half", "navatala_half_to_float",
    "navatala_gpu_create_context", "navatala_gpu_destroy_context", "navatala_gpu_buffer_size",
}
EXEC_SYMBOLS = {
    "navatala_gpu_exec_device_identity", "navatala_gpu_exec_launch_receipt", "navatala_gpu_exec_graph_identity",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def command(args, log=None):
    completed = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, timeout=180, check=False)
    if log is not None:
        log.write_text(completed.stdout)
    require(completed.returncode == 0,
            f"{args[0]} exited {completed.returncode}" + (f". Details in {log}" if log else ""))
    return completed.stdout


def snapshot(prefix):
    entries = {}
    for path in sorted(prefix.rglob("*")):
        name = path.relative_to(prefix).as_posix()
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            destination = path.readlink()
            require(not destination.is_absolute() and path.resolve(strict=True).is_relative_to(prefix),
                    f"non-relocatable package symlink {name}")
            entries[name] = ("link", str(destination))
        elif stat.S_ISDIR(mode):
            entries[name] = ("directory", "")
        else:
            require(stat.S_ISREG(mode), f"non-regular package file {name}")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            entries[name] = ("file", digest.hexdigest())
    require(entries, f"empty installation {prefix}")
    return entries


def reject_collisions(legacy, execution):
    collisions = sorted(name for name in legacy.keys() & execution.keys()
                        if legacy[name][0] != "directory" or execution[name][0] != "directory")
    require(not collisions, f"packages would overwrite the same path {', '.join(collisions[:8])}")


def install(source, build, prefix, log):
    if build:
        command(["cmake", "--install", source, "--prefix", prefix], log)
    else:
        shutil.copytree(source, prefix, symlinks=True, dirs_exist_ok=True)


def sole(prefix, name):
    matches = list(prefix.rglob(name))
    require(len(matches) == 1 and matches[0].is_file(), f"expected one installed {name} in {prefix}")
    return matches[0]


def dynamic_entries(path, key):
    return set(re.findall(r"\(" + key + r"\)[^\n]*?\[([^]]+)\]", command(["readelf", "-d", path])))


def symbols(path, scope):
    output = command(["nm", "-D", "--format=posix", scope, path])
    return {line.split()[0].split("@")[0] for line in output.splitlines() if line.strip()}


def runtime_identity(prefix, filename, expected_exports):
    library = sole(prefix, filename)
    sonames = dynamic_entries(library, "SONAME")
    require(len(sonames) == 1, f"expected one SONAME for {filename}")
    soname = next(iter(sonames))
    require(soname == filename or soname.startswith(filename + "."), f"unexpected SONAME {soname}")
    exports = symbols(library, "--defined-only")
    require(expected_exports <= exports, f"missing required {filename} ABI symbols {expected_exports - exports}")
    if expected_exports == LEGACY_SYMBOLS:
        require(not any(name.startswith("navatala_gpu_exec_") for name in exports),
                "legacy runtime exports execution names")
    else:
        require(not any(name.startswith("navatala_") and not name.startswith("navatala_gpu_exec_")
                        for name in exports), "execution runtime exports legacy names")
    return soname


def reject_alternate_providers(prefix, filename):
    primary = sole(prefix, filename).resolve()
    elf_files = set()
    for path in prefix.rglob("*"):
        if not path.is_file():
            continue
        actual = path.resolve()
        if actual == primary or actual in elf_files:
            continue
        with actual.open("rb") as stream:
            if stream.read(4) != b"\x7fELF":
                continue
        elf_files.add(actual)
        exports = symbols(actual, "--defined-only")
        require(not LEGACY_SYMBOLS & exports and not any(
            name.startswith("navatala_gpu_exec_") for name in exports),
            f"unexpected ABI provider {actual.relative_to(prefix)}")


def build_consumers(source, prefix, work, legacy_soname, exec_soname, cuda_stubs):
    build = work / (prefix.name + "-consumers")
    configure = ["cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                 f"-DINSTALL_ROOT={prefix}", f"-DWITH_LEGACY={'ON' if legacy_soname else 'OFF'}",
                 f"-DWITH_EXEC={'ON' if exec_soname else 'OFF'}"]
    if cuda_stubs is not None:
        configure.append(f"-DRPATH_LINK_DIR={cuda_stubs}")
    command(configure, work / (prefix.name + "-configure.log"))
    cache = (build / "CMakeCache.txt").read_text()
    packages = []
    if legacy_soname:
        packages.append("gpu_runtime")
    if exec_soname:
        packages.append("navatala_gpu")
    for package in packages:
        resolved = re.search(rf"^{package}_DIR:PATH=(.+)$", cache, re.M)
        require(resolved is not None and Path(resolved[1]).resolve().is_relative_to(prefix),
                f"{package} was resolved outside the installation {prefix}")
    command(["cmake", "--build", build, "--parallel", "2"], work / (prefix.name + "-build.log"))

    if not legacy_soname:
        probes = ("exec",)
    elif not exec_soname:
        probes = ("legacy",)
    else:
        probes = ("legacy", "legacy-first", "exec-first")
    for probe in probes:
        for language in ("c", "cpp"):
            binary = build / "bin" / f"{probe}-{language}"
            needed = dynamic_entries(binary, "NEEDED")
            imports = symbols(binary, "--undefined-only")
            if probe != "exec":
                require(legacy_soname in needed and LEGACY_SYMBOLS <= imports,
                        f"{binary.name} did not link the legacy ABI")
            else:
                require(not any(name == "libgpu_runtime.so" or name.startswith("libgpu_runtime.so.")
                                for name in needed) and not LEGACY_SYMBOLS & imports,
                        f"{binary.name} gained a legacy dependency")
            if probe != "legacy":
                require(exec_soname in needed and EXEC_SYMBOLS <= imports,
                        f"{binary.name} did not link the execution ABI")
                if language == "cpp":
                    members = command(["nm", "-C", "--defined-only", binary])
                    require("GpuRuntime::ExecutionHost::admitPackage(" in members,
                            f"{binary.name} did not link the execution host archive")
            else:
                require(exec_soname not in needed and not any(
                    name.startswith("navatala_gpu_exec_") for name in imports),
                    f"{binary.name} gained an execution dependency")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("legacy", "exec"):
        variants = parser.add_mutually_exclusive_group(required=True)
        variants.add_argument(f"--{name}-build", type=Path, help="configured CMake build with artifacts already built")
        variants.add_argument(f"--{name}-prefix", type=Path, help="separate staging prefix with the actual installed package")
    parser.add_argument("--work-dir", required=True, type=Path, help="fresh scratch directory")
    parser.add_argument("--cuda-stubs", type=Path, help="CUDA SDK linker stubs, used only at link time")
    args = parser.parse_args()
    require(sys.platform.startswith("linux"), "the coexistence gate requires Linux ELF tools")
    work = args.work_dir.resolve()
    legacy_input = (args.legacy_build or args.legacy_prefix).resolve(strict=True)
    exec_input = (args.exec_build or args.exec_prefix).resolve(strict=True)
    for source in (legacy_input, exec_input):
        require(source.is_dir() and not work.is_relative_to(source), "scratch must be outside the input installations")
    if args.legacy_build is not None:
        settings = (legacy_input / "CMakeCache.txt").read_text()
        require("GPU_RUNTIME_NAVATALA_FFI_STUB:BOOL=OFF" in settings, "legacy build must use the real FFI")
    work.mkdir(parents=True, exist_ok=False)
    temporary = work / "tmp"
    temporary.mkdir()
    for name in ("TMPDIR", "TMP", "TEMP"):
        os.environ[name] = str(temporary)
    os.environ.pop("DESTDIR", None)
    cuda_stubs = None
    if args.cuda_stubs is not None:
        cuda_stubs = work / "cuda-link"
        cuda_stubs.mkdir()
        target = (args.cuda_stubs / "libcuda.so").resolve(strict=True)
        require(dynamic_entries(target, "SONAME") == {"libcuda.so.1"}, "unexpected CUDA link stub SONAME")
        (cuda_stubs / "libcuda.so.1").symlink_to(target)
        (cuda_stubs / "libcuda.so").symlink_to(target)

    legacy = work / "legacy-alone"
    execution = work / "exec-alone"
    install(legacy_input, args.legacy_build, legacy, work / "legacy-alone-install.log")
    install(exec_input, args.exec_build, execution, work / "exec-alone-install.log")
    legacy_files, exec_files = snapshot(legacy), snapshot(execution)
    reject_collisions(legacy_files, exec_files)
    require(legacy_files.get("include/navatala/navatala_ffi.h") == ("file", LEGACY_HEADER_SHA256),
            "legacy header differs from the published ABI 6 header")
    require(exec_files.get("include/navatala_gpu/exec.h", ("missing", ""))[0] == "file",
            "execution header was not installed")
    legacy_soname = runtime_identity(legacy, "libgpu_runtime.so", LEGACY_SYMBOLS)
    exec_soname = runtime_identity(execution, "libnavatala_gpu_runtime.so", EXEC_SYMBOLS)
    sole(execution, "libnavatala_gpu_host.a")
    reject_alternate_providers(legacy, "libgpu_runtime.so")
    reject_alternate_providers(execution, "libnavatala_gpu_runtime.so")

    fixture = Path(__file__).resolve().parent
    consumer = work / "source"
    consumer.mkdir()
    shutil.copyfile(fixture / "test_coexistence.cmake.in", consumer / "CMakeLists.txt")
    for language in ("c", "cpp"):
        shutil.copyfile(fixture / "test_coexistence.c", consumer / f"probe.{language}")
    build_consumers(consumer, legacy, work, legacy_soname, None, cuda_stubs)
    build_consumers(consumer, execution, work, None, exec_soname, cuda_stubs)

    packages = (
        (legacy_input, args.legacy_build, legacy_files),
        (exec_input, args.exec_build, exec_files),
    )
    for name, order in (("legacy-then-exec", packages), ("exec-then-legacy", packages[::-1])):
        prefix = work / name
        first, second = order
        install(first[0], first[1], prefix, work / (name + "-first-install.log"))
        initial = snapshot(prefix)
        require(initial == first[2], f"the first package differs from its isolated install in {name}")
        reject_collisions(initial, second[2])
        install(second[0], second[1], prefix, work / (name + "-second-install.log"))
        final = snapshot(prefix)
        require(all(final.get(path) == record for path, record in initial.items()),
                f"the second package overwrote the first in {name}")
        require(final == legacy_files | exec_files, f"the installed union differs from isolated installs in {name}")
        (work / (name + "-sha256.json")).write_text(json.dumps(final, indent=2, sort_keys=True) + "\n")
        build_consumers(consumer, prefix, work, legacy_soname, exec_soname, cuda_stubs)

    print("Both install and header orders pass in C and C++. Legacy ABI 6 and execution ABI 15 coexist.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"Runtime coexistence check failed. {error}")
