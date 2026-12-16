#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build and verify local Community GPU packages with hipcc or nvcc."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

from navatala_gpu_binary_metadata import (
    CUDA_CXX_STANDARD, check_cuda_elf, cuda_parameters, cuda_resources, inspect_hip, require,
    cuda_offline_parameters, cuda_shared_memory_consistent, hip_target_flags, is_cuda_target,
)

SCHEMA = "navatala_gpu_runtime_package_v1"
PROGRAMS = "sealed_programs_v1"
MAX_ARTIFACT = 64 * 1024 * 1024
MAX_PACKAGE_ARTIFACTS = 256 * 1024 * 1024
MAX_MANIFEST = 1024 * 1024
# nvcc uses its host compiler for preprocessing. Keep these floating-point
# options in the exact build vector and in the verified manifest.
CUDA_HOST_OPTIONS = "-Xcompiler=-frounding-math,-ffp-contract=off,-fno-fast-math"
CUDA_FLAGS = ("-x", "cu", "--cubin", "-O2", f"--std={CUDA_CXX_STANDARD}", "--fmad=false", "--ftz=false", "--prec-div=true",
              "--prec-sqrt=true", CUDA_HOST_OPTIONS, "-Xptxas=-v")
HIP_FLAGS = ("-x", "hip", "--genco", "-O2", "-std=c++17", "-ffp-contract=off", "-fno-fast-math", "-ffile-prefix-map=.=.",
             "-fno-unsafe-math-optimizations", "-fno-gpu-approx-transcendentals",
             "-fhip-fp32-correctly-rounded-divide-sqrt", "-fuse-cuid=none", "-mcode-object-version=6",
             "--no-gpu-bundle-output")
ABI_KEYS = {"name", "ordinal", "role", "access", "memoryKind", "required", "minimumBytes", "maximumBytes",
            "alignment", "paramsLayout", "scalarCount", "scalarBytes", "kind", "offset", "size"}
KIND_WIDTH = {"buffer": 8, "u32": 4, "u64": 8, "f64": 8}
RESOURCE_KEYS = {
    "cuda": {"registers", "stackBytes", "sharedBytes", "localBytes", "spillStoreBytes", "spillLoadBytes",
             "laneWidth", "dynamicStack"},
    "hip": {"vgpr", "sgpr", "sharedBytes", "localBytes", "sgprSpills", "vgprSpills", "laneWidth", "dynamicStack"},
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def parse_json(data):
    def checked_object(pairs):
        names = {}
        for key, value in pairs:
            require(key not in names, f"duplicate package field {key}")
            names[key] = value
        return names

    return json.loads(data, object_pairs_hook=checked_object)


def bounded_read(path, limit):
    require(path.is_file() and not path.is_symlink(), "invalid package file")
    with path.open("rb") as source:
        data = source.read(limit + 1)
    require(0 < len(data) <= limit, "package file size out of bounds")
    return data


def tool_digest(path):
    fingerprint = hashlib.sha256()
    with path.open("rb") as tool:
        for chunk in iter(lambda: tool.read(1024 * 1024), b""):
            fingerprint.update(chunk)
    return fingerprint.hexdigest()


def identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value) is not None


def natural(number):
    return type(number) is int and 0 <= number < 2**64


def target(architecture, lane_width):
    """Select the exact toolchain flags for a Community image and wave size."""
    require(type(lane_width) is int, "invalid lane width")
    if is_cuda_target(architecture) and lane_width == 32:
        return "cuda", "cubin", (*CUDA_FLAGS, f"-arch={architecture}")
    if hip_target_flags(architecture) is not None:
        if lane_width == (64 if architecture.startswith("gfx9") else 32):
            return "hip", "hsaco", (*HIP_FLAGS, f"--offload-arch={architecture}")
    raise ValueError("unsupported community target or lane width")


def validate_abi(arguments, actual, backend):
    require(isinstance(arguments, list) and 0 < len(arguments) <= 256, "invalid argument roster")
    require(isinstance(actual, list) and len(arguments) == len(actual), "observed parameter count differs from the ABI")
    observed_keys = {"offset", "size", "byPointer"} if backend == "hip" else {"offset", "size"}
    names = set()
    end = 0
    for ordinal, (argument, observed) in enumerate(zip(arguments, actual)):
        require(isinstance(argument, dict) and set(argument) == ABI_KEYS and isinstance(observed, dict) and
                set(observed) == observed_keys, "invalid ABI argument shape")
        name, kind = argument["name"], argument["kind"]
        require(identifier(name) and name not in names and argument["ordinal"] == ordinal, "invalid ABI argument identity")
        names.add(name)
        size = KIND_WIDTH.get(kind)
        offset = argument["offset"]
        require(size is not None and natural(offset) and natural(offset + size) and offset >= end and offset % size == 0 and
                natural(argument["size"]) and argument["size"] == size and
                natural(observed["offset"]) and natural(observed["size"]) and
                observed["offset"] == offset and observed["size"] == size, "observed parameter extent differs from the ABI")
        end = offset + size
        if "byPointer" in observed:
            require(type(observed["byPointer"]) is bool and observed["byPointer"] == (kind == "buffer"),
                    "observed pointer kind differs from the ABI")
        for key in ("ordinal", "role", "access", "memoryKind", "minimumBytes", "maximumBytes", "alignment", "scalarCount", "scalarBytes"):
            require(natural(argument[key]), f"invalid ABI {key}")
        require(isinstance(argument["paramsLayout"], str) and type(argument["required"]) is bool, "invalid typed ABI fields")
        if kind != "buffer":
            require(all(argument[key] == 0 for key in ("role", "access", "memoryKind", "scalarCount", "scalarBytes"))
                    and all(argument[key] == size for key in ("minimumBytes", "maximumBytes", "alignment"))
                    and argument["required"] and not argument["paramsLayout"], "invalid scalar binding declaration")
        else:
            role, access = argument["role"], argument["access"]
            require(role <= 5 and access <= 2 and argument["memoryKind"] <= 2, "invalid buffer argument tags")
            require(access == 0 if role in (0, 3, 4) else access != 0 if role == 1 else access == 1,
                    "invalid buffer role and access")
            minimum, maximum, alignment = argument["minimumBytes"], argument["maximumBytes"], argument["alignment"]
            require((maximum == 0 or minimum <= maximum) and alignment > 0 and alignment & (alignment - 1) == 0,
                    "invalid buffer size or alignment")
            require(bool(argument["paramsLayout"]) == (role == 3), "invalid parameter-buffer layout")
            count, width = argument["scalarCount"], argument["scalarBytes"]
            if role == 4:
                require(count > 0 and width > 0 and minimum <= count * width <= 64
                        and (maximum == 0 or count * width <= maximum), "invalid count-buffer schema")
            else:
                require(count == 0 and width == 0, "unexpected count-buffer schema")


def validate_resources(backend, width, limits, resources):
    fields = RESOURCE_KEYS[backend]
    require(isinstance(limits, dict) and set(limits) == fields - ({"laneWidth", "dynamicStack"} if backend == "cuda" else {"laneWidth"})
            and isinstance(resources, dict) and set(resources) == fields, "resource fields do not match the backend profile")
    require(natural(resources["laneWidth"]) and resources["laneWidth"] == width, "observed wave or warp width differs")
    spill_fields = ("spillStoreBytes", "spillLoadBytes") if backend == "cuda" else ("sgprSpills", "vgprSpills")
    require(all(resources[key] == 0 for key in spill_fields), "kernel spills are not supported")
    if backend == "cuda":
        require(resources["dynamicStack"] is None, "CUDA dynamic-stack safety requires an independent observation")
    else:
        require(limits["dynamicStack"] is False and resources["dynamicStack"] is False,
                "HIP dynamic stack is present or unobserved")
    for key in set(limits) - {"dynamicStack"}:
        require(natural(limits[key]) and natural(resources[key]) and resources[key] <= limits[key],
                f"missing or exceeded resource limit {key}")


def compiler_output(command, cwd, *, backend="cuda", stderr_text=True):
    """(stdout, stderr) of a successful command. `stderr_text=False` returns "" for stderr without decoding it (the
    compiler version capture needs stdout only, and a non-UTF-8 diagnostic must not reject the compiler);
    the stderr of a failed command is always kept, decoded with replacement, in the error message."""
    # Keep the host tool search path, temporary directories and locale. Vendor
    # drivers also forward their environment to assemblers and host compilers.
    # Give those children the same limited environment as the selected driver.
    environment = {key: os.environ[key] for key in
                   ("PATH", "TMPDIR", "TMP", "TEMP", "LANG", "LC_ALL", "LC_CTYPE")
                   if key in os.environ}
    if backend == "hip":
        # The selected driver discovers its SDK from its own installation. Accept
        # matching ambient locations for compatibility, then let that discovery run.
        sdk = Path(command[0]).resolve().parent.parent
        for key in ("HIP_PATH", "HIP_CLANG_PATH", "ROCM_PATH"):
            override = os.environ.get(key, "")
            if override:
                location = Path(override)
                require(sdk != sdk.parent and location.is_absolute() and location.resolve().is_relative_to(sdk),
                        f"community HIP {key} must name a location inside the selected ROCm SDK")
        environment["HIP_PLATFORM"] = "amd"
    result = subprocess.run(command, cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
                            capture_output=True, timeout=300)
    require(result.returncode == 0, f"{Path(command[0]).name} failed: {result.stderr.decode(errors='replace')[-3000:]}")
    return result.stdout.decode("utf-8"), result.stderr.decode("utf-8") if stderr_text else ""


def validate_companion_headers(headers):
    require(isinstance(headers, list) and 0 < len(headers) <= 32, "invalid companion header inventory")
    names = set()
    for header in headers:
        require(isinstance(header, dict) and set(header) == {"name", "sha256"}, "invalid companion header row")
        name = header["name"]
        require(identifier(name) and ".." not in name and name != "kernel.cpp"
                and name.endswith((".h", ".hpp", ".cuh")), "invalid companion header name")
        require(valid_digest(header["sha256"]), "invalid companion header SHA-256")
        require(name.casefold() not in names, "duplicate companion headers")
        names.add(name.casefold())


def build(spec_path, output, compiler, cuobjdump=None, ordinal=None, *, offline_arch=None):
    spec_data = bounded_read(spec_path, MAX_MANIFEST)
    spec = parse_json(spec_data)
    # Older source specifications may contain an unused host inventory.
    # It is never consulted or copied into the package.
    require(isinstance(spec, dict) and set(spec) - {"dependencies"} ==
            {"packageId", "architecture", "laneWidth", "projectionSha256", "modules"}
            and identifier(spec["packageId"]) and valid_digest(spec["projectionSha256"]), "invalid build specification")
    architecture, width = spec["architecture"], spec["laneWidth"]
    backend, kind, flags = target(architecture, width)
    require(ordinal is None or (natural(ordinal) and ordinal <= 0x7fffffff), "invalid device ordinal")
    if backend == "cuda":
        require(cuobjdump is not None, "CUDA requires cuobjdump")
        require((ordinal is None) != (offline_arch is None), "select --ordinal or --architecture for CUDA")
        require(offline_arch is None or offline_arch == architecture, "offline architecture differs from specification")
    else:
        require(offline_arch is None, "--architecture selects offline CUDA inspection only")
    require(isinstance(spec["modules"], list) and spec["modules"], "invalid build module roster")
    require(not output.exists() and not output.is_symlink(), "package output already exists")
    compiler = compiler.resolve(strict=True)
    require(compiler.name == ("nvcc" if backend == "cuda" else "hipcc"), "unexpected backend compiler")
    cuobjdump = cuobjdump.resolve(strict=True) if cuobjdump else None
    sources = spec_path.resolve(strict=True).parent
    records = []
    companion_headers = {}
    module_keys = {"id", "entry", "source", "arguments", "limits"}
    ids = set()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".community-package-") as temp:
        root = Path(temp)
        package = root / "package"
        package.mkdir()
        toolchain = {"compiler": compiler.name, "compilerSha256": tool_digest(compiler)}
        # Record compiler version stdout separately from diagnostics.
        compiler_id, _ = compiler_output([compiler, "--version"], root, backend=backend, stderr_text=False)
        toolchain["version"] = compiler_id
        if backend == "cuda":
            inspector_id, stderr = compiler_output([cuobjdump, "--version"], root)
            toolchain["inspectorVersion"] = inspector_id + stderr
            toolchain["inspectorSha256"] = tool_digest(cuobjdump)
        for module in spec["modules"]:
            require(isinstance(module, dict) and set(module) - {"includes"} == module_keys,
                    "invalid module specification")
            module_id, entry, name = module["id"], module["entry"], module["source"]
            require(identifier(module_id) and module_id not in ids and identifier(name) and
                    name.endswith((".cu", ".hip", ".cpp")) and isinstance(entry, str) and
                    re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", entry), "invalid module identity")
            ids.add(module_id)
            headers = []
            if "includes" in module:
                headers = module["includes"]
                validate_companion_headers(headers)
                companion_headers[module_id] = headers
            source = bounded_read(sources / name, MAX_ARTIFACT)
            # Give each vendor the same snapshotted generated source bytes.
            suffix = "co" if backend == "hip" else "cubin"
            artifact = package / f"{module_id}.{suffix}"
            with tempfile.TemporaryDirectory(dir=root, prefix=f"work_{module_id}_") as work_path:
                work = Path(work_path)
                relative_artifact = artifact.relative_to(root)
                (work / relative_artifact.parent).mkdir()
                (work / "kernel.cpp").write_bytes(source)
                for header in headers:
                    data = bounded_read(sources / header["name"], MAX_ARTIFACT)
                    require(digest(data) == header["sha256"],
                            f"companion header SHA-256 differs: {header['name']}")
                    (work / header["name"]).write_bytes(data)
                stdout, stderr = compiler_output([compiler, *flags, "kernel.cpp", "-o", relative_artifact], work,
                                                 backend=backend)
                compiler_log = stdout + stderr
                (work / relative_artifact).rename(artifact)
            data = bounded_read(artifact, MAX_ARTIFACT)
            require(isinstance(module["arguments"], list) and 0 < len(module["arguments"]) <= 256, "invalid argument roster")
            if backend == "cuda":
                resources, _ = compiler_output([cuobjdump, "-res-usage", artifact], root)
                report, ptxas_shared = cuda_resources(resources, compiler_log, entry)
                count = len(module["arguments"])
                if offline_arch is not None:
                    elf, _ = compiler_output([cuobjdump, "-elf", artifact], root)
                    params = cuda_offline_parameters(data, architecture, entry, count, elf)
                    lanes = 32
                else:
                    params, lanes, registers, shared, reserved = cuda_parameters(
                        data, architecture, entry, count, ordinal)
                    require(report["registers"] == registers and cuda_shared_memory_consistent(
                        architecture, ptxas_shared, report["sharedBytes"], shared, reserved),
                            "CUDA SDK observations disagree")
                observations = {"parameters": params, "resources": {**report, "laneWidth": lanes, "dynamicStack": None}}
            else:
                observations = inspect_hip(data, architecture, entry)
            validate_abi(module["arguments"], observations["parameters"], backend)
            validate_resources(backend, width, module["limits"], observations["resources"])
            records.append({"id": module_id, "entry": entry, "file": artifact.name, "sha256": digest(data),
                            "sourceSha256": digest(source), "abiSha256": digest(canonical(module["arguments"])),
                            "inspectionSha256": digest(canonical(observations)), "arguments": module["arguments"],
                            "limits": module["limits"], "inspection": observations})
        build_record = {"specSha256": digest(spec_data), "toolchain": toolchain}
        if companion_headers:
            build_record["includes"] = companion_headers
        manifest = {"schema": SCHEMA, "programs": PROGRAMS, "profile": "SEALED_EXACT", "packageId": spec["packageId"],
                    "backend": backend, "kind": kind, "architecture": architecture, "laneWidth": width,
                    "projectionSha256": spec["projectionSha256"], "buildRecordSha256": digest(canonical(build_record)),
                    "buildRecord": build_record, "compileFlags": list(flags), "modules": records}
        payload = canonical(manifest)
        (package / "manifest.json").write_bytes(payload)
        checksum = digest(payload)
        (package / "manifest.sha256").write_bytes((checksum + "\n").encode("ascii"))
        verify(package, checksum, architecture)
        package.rename(output)
    return checksum


def verify(root, expected_sha=None, architecture=None):
    """Check local consistency and, if supplied, a caller's independent manifest digest."""
    require(root.is_dir() and not root.is_symlink(), "invalid package directory")
    raw = bounded_read(root / "manifest.json", MAX_MANIFEST)
    checksum = digest(raw)
    require(bounded_read(root / "manifest.sha256", 65) == (checksum + "\n").encode("ascii"),
            "manifest SHA-256 mismatch")
    require(expected_sha is None or expected_sha == checksum, "manifest differs from requested SHA-256")
    manifest = parse_json(raw)
    require(isinstance(manifest, dict) and set(manifest) == {"schema", "programs", "profile", "packageId", "backend",
            "kind", "architecture", "laneWidth", "projectionSha256", "buildRecordSha256", "buildRecord", "compileFlags",
            "modules"} and canonical(manifest) == raw, "invalid canonical community manifest")
    width = manifest["laneWidth"]
    require(architecture is None or architecture == manifest["architecture"],
            "package target differs from requested architecture")
    architecture = manifest["architecture"]
    backend, kind, flags = target(architecture, width)
    build_record = manifest["buildRecord"]
    toolchain = build_record["toolchain"]
    keys = {"compiler", "compilerSha256", "version"}
    if backend == "cuda":
        keys.update(("inspectorVersion", "inspectorSha256"))
    require(isinstance(build_record, dict) and set(build_record) - {"includes"} == {"toolchain", "specSha256"}
            and valid_digest(build_record["specSha256"]) and isinstance(toolchain, dict) and set(toolchain) == keys
            and toolchain["compiler"] == ("nvcc" if backend == "cuda" else "hipcc")
            and all(valid_digest(toolchain[k]) if k.endswith("Sha256") else
                    isinstance(toolchain[k], str) and toolchain[k] for k in keys), "invalid compiler build record")
    require(manifest["schema"] == SCHEMA and manifest["programs"] == PROGRAMS and manifest["profile"] == "SEALED_EXACT"
            and manifest["architecture"] == architecture and manifest["backend"] == backend and manifest["kind"] == kind
            and manifest["compileFlags"] == list(flags) and identifier(manifest["packageId"])
            and valid_digest(manifest["projectionSha256"])
            and digest(canonical(manifest["buildRecord"])) == manifest["buildRecordSha256"], "community package identity differs")
    require(isinstance(manifest["modules"], list) and manifest["modules"], "invalid module roster")
    images = {}
    files = {"manifest.json", "manifest.sha256"}
    byte_count = 0
    for module in manifest["modules"]:
        require(isinstance(module, dict) and set(module) == {"id", "entry", "file", "sha256", "sourceSha256", "abiSha256",
                "inspectionSha256", "arguments", "limits", "inspection"}, "invalid community module")
        module_id, name = module["id"], module["file"]
        # HIP keeps compatibility with the earlier .hsaco suffix.
        filenames = (f"{module_id}.co", f"{module_id}.hsaco") if backend == "hip" else (f"{module_id}.cubin",)
        require(identifier(module_id) and module_id not in images and name in filenames
                and isinstance(module["entry"], str) and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", module["entry"])
                and valid_digest(module["sourceSha256"]), "invalid community module identity")
        data = bounded_read(root / name, MAX_ARTIFACT)
        byte_count += len(data)
        require(byte_count <= MAX_PACKAGE_ARTIFACTS, "package image inventory exceeds byte limit")
        require(digest(data) == module["sha256"], "artifact SHA-256 mismatch")
        observed = module["inspection"]
        require(isinstance(observed, dict) and set(observed) == {"parameters", "resources"}
                and digest(canonical(observed)) == module["inspectionSha256"]
                and digest(canonical(module["arguments"])) == module["abiSha256"], "invalid inspection or ABI digest")
        if backend == "hip":
            require(observed == inspect_hip(data, architecture, module["entry"]), "HIP object differs from the inspected ABI")
        else:
            check_cuda_elf(data, module["entry"], architecture)
        validate_abi(module["arguments"], observed["parameters"], backend)
        validate_resources(backend, width, module["limits"], observed["resources"])
        images[module_id] = data
        files.add(name)
    for member in root.iterdir():
        require(member.name in files, "unlisted package file")
    if "includes" in build_record:
        inventory = build_record["includes"]
        require(isinstance(inventory, dict) and inventory and set(inventory).issubset(images),
                "invalid build record companion headers")
        for headers in inventory.values():
            validate_companion_headers(headers)
    return manifest, images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    stage = sub.add_parser("build")
    stage.add_argument("spec", type=Path)
    stage.add_argument("output", type=Path)
    stage.add_argument("--compiler", type=Path, required=True, help="path to hipcc or nvcc")
    stage.add_argument("--cuobjdump", type=Path, help="path to cuobjdump (CUDA)")
    mode = stage.add_mutually_exclusive_group()
    mode.add_argument("--ordinal", type=int, help="inspect on this CUDA device")
    mode.add_argument("--architecture", help="inspect a CUDA cubin offline for this exact target")
    check = sub.add_parser("verify")
    path = check.add_mutually_exclusive_group(required=True)
    path.add_argument("root", type=Path, nargs="?")
    path.add_argument("--package", type=Path, metavar="DIR")
    check.add_argument("--manifest-sha256", help="also check an independent SHA-256 digest")
    check.add_argument("--architecture", help="also check the expected target")
    args = parser.parse_args()
    try:
        if args.operation == "build":
            print(build(args.spec, args.output, args.compiler, args.cuobjdump, args.ordinal,
                        offline_arch=args.architecture))
        else:
            manifest, images = verify(args.package or args.root, args.manifest_sha256, args.architecture)
            print(f"Community package verified-local ({manifest['architecture']}, {len(images)} modules)")
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Community package refused: {error}\n")


if __name__ == "__main__":
    main()
