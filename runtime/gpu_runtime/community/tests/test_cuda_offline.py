# SPDX-License-Identifier: Apache-2.0
"""Offline GPU controls, independent of the toolkit and driver."""

from pathlib import Path
import json
import tempfile
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import navatala_gpu_binary_metadata as metadata
import navatala_gpu_package as package


def slot(ordinal, offset, size):
    return f"""
    <0x{ordinal+2}>
    Attribute: EIATTR_KPARAM_INFO
    Format: EIFMT_SVAL
    Value: Index : 0x0 Ordinal : {ordinal:#x} Offset : {offset:#x} Size : {size:#x}
    Pointee's logAlignment : 0x0 Space : 0x0 cbank : 0x1f Parameter Space : CBANK
"""


SECTION = """
.nv.info.sum
    <0x1>
    Attribute: EIATTR_CBANK_PARAM_SIZE
    Format: EIFMT_HVAL
    Value: 0x10
""" + slot(1, 8, 8) + slot(0, 0, 4)
REPORT = ("64-bit ELF: type=ET_EXEC, ABI=8, sm=86, toolkit=13.0\n"
          ".nv.info.sumOther\n" + slot(9, 0, 8) + SECTION + ".nv.info.sum2\n" + slot(8, 0, 4))
ROWS = [(9, b".nv.info.sum", 0x70000000, 64, 13, b"x"), (13, b".text.sum", 1, 0, 0, b"x")]


class CudaSharedMemoryTests(unittest.TestCase):
    def test_exact_reserve_only_on_nonzero_blackwell_allocations(self):
        for arch, ptxas, dump, driver, reserved, expected in (
                ("sm_86", 6144, 6144, 6144, 1024, True),
                ("sm_120", 0, 0, 0, 1024, True),
                ("sm_120", 6144, 7168, 6144, 1024, True),
                ("sm_120", 8704, 9728, 8704, 1024, True),
                ("sm_120", 6144, 6144, 6144, 1024, True),
                ("sm_100", 6144, 6400, 6144, 256, True),
                ("sm_86", 6144, 7168, 6144, 1024, False),
                ("sm_120", 0, 1024, 0, 1024, False),
                ("sm_120", 6144, 6656, 6144, 1024, False),
                ("sm_120", 6144, 8192, 6144, 1024, False),
                ("sm_120", 6144, 5120, 6144, 1024, False),
                ("sm_120", 6144, 7168, 6144, 0, False),
                ("sm_120", 7168, 7168, 6144, 1024, False),
                ("sm_86", 0, 6144, 6144, 1024, False),
                ("sm_120", 1024, 0, 0, 1024, False)):
            with self.subTest(case=(arch, ptxas, dump, driver, reserved)):
                self.assertEqual(metadata.cuda_shared_memory_consistent(
                    arch, ptxas, dump, driver, reserved), expected)

    @staticmethod
    def compiler_log(name, smem):
        return (f"ptxas info : Compiling entry function '{name}' for 'sm_120'\n"
                f"ptxas info : Function properties for {name}\n"
                "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                f"ptxas info : Used 32 registers{smem}\n")

    def test_entry_scoped_smem(self):
        log = self.compiler_log("first", ", 6144 bytes smem") + self.compiler_log("next", "")
        for name, shared in (("first", 6144), ("next", 0)):
            dump = f"Function {name}:\nREG:32 STACK:0 SHARED:{shared} LOCAL:0"
            self.assertEqual(metadata.cuda_resources(dump, log, name)[1], shared)
        with self.assertRaisesRegex(ValueError, "ambiguous CUDA static"):
            metadata.cuda_resources(dump, self.compiler_log("next", ", 4 bytes smem, 8 bytes smem"), "next")

    def test_live_device_reserve_query(self):
        def attribute(values):
            def get(out, key, handle):
                out._obj.value = values[key.value]
                return 0
            return get

        with patch.object(metadata, "check_cuda_elf"), patch.object(metadata.C, "CDLL") as library:
            driver = library.return_value
            for name in ("cuInit", "cuDeviceGet", "cuCtxCreate_v2", "cuModuleLoadData",
                         "cuModuleGetFunction", "cuCtxDestroy_v2"):
                getattr(driver, name).return_value = 0
            driver.cuDeviceGetAttribute.side_effect = attribute({75: 12, 76: 0, 10: 32, 111: 1024})
            driver.cuFuncGetAttribute.side_effect = attribute({6: 120, 4: 32, 1: 6144})
            driver.cuFuncGetParamInfo.return_value = 1
            self.assertEqual(metadata.cuda_parameters(b"image", "sm_120", "store", 0, 0),
                             ([], 32, 32, 6144, 1024))

    def test_package_keeps_total_and_matches_offline_bytes(self):
        def tool(args, root, **kwargs):
            if "-res-usage" in args:
                return "Function store:\nREG:32 STACK:0 SHARED:7168 LOCAL:0", ""
            if "-o" in args:
                (root / args[-1]).write_bytes(b"image")
                return "", self.compiler_log("store", ", 6144 bytes smem")
            return "tool output", ""

        arg = dict(name="dst", ordinal=0, role=2, access=1, memoryKind=0, required=True,
                   minimumBytes=4, maximumBytes=4, alignment=4, paramsLayout="", scalarCount=0,
                   scalarBytes=0, kind="buffer", offset=0, size=8)
        limits = dict(registers=32, spillLoadBytes=0, spillStoreBytes=0, stackBytes=0,
                      sharedBytes=7168, localBytes=0)
        module = dict(id="store", entry="store", arguments=[arg], source="store.cpp", limits=limits)
        spec = dict(packageId="test", architecture="sm_120", laneWidth=32,
                    projectionSha256=package.digest(b"source"), modules=[module])
        params = [{"offset": 0, "size": 8}]
        with tempfile.TemporaryDirectory() as tmp, patch.object(package, "compiler_output", tool), \
                patch.object(package, "cuda_offline_parameters", return_value=params), \
                patch.object(package, "check_cuda_elf"), patch.object(package, "cuda_parameters") as live:
            root = Path(tmp)
            for name in ("store.cpp", "nvcc", "cuobjdump"):
                (root / name).write_bytes(b"source")
            path = root / "spec.json"

            def build(name, **kwargs):
                path.write_bytes(package.canonical(spec))
                package.build(path, root / name, root / "nvcc", root / "cuobjdump", **kwargs)
                return (root / name / "manifest.json").read_bytes()

            offline = build("offline", offline_arch="sm_120")
            live.assert_not_called()
            live.return_value = (params, 32, 32, 6144, 1024)
            self.assertEqual(build("live", ordinal=0), offline)
            resources = json.loads(offline)["modules"][0]["inspection"]["resources"]
            self.assertEqual(resources["sharedBytes"], 7168)
            self.assertEqual(set(resources), set(package.RESOURCE_KEYS["cuda"]))
            limits["sharedBytes"] = 6144
            with self.assertRaisesRegex(ValueError, "resource limit sharedBytes"):
                build("under", ordinal=0)
            limits["sharedBytes"] = 7168
            for registers, shared, reserve in ((31, 6144, 1024), (32, 6144, 512), (32, 7168, 1024)):
                live.return_value = (params, 32, registers, shared, reserve)
                with self.assertRaisesRegex(ValueError, "CUDA SDK observations disagree"):
                    build("mismatch", ordinal=0)


class CommunityTargetTests(unittest.TestCase):
    def test_build_and_verify_target_selection(self):
        for arch in ("sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120", "sm_121"):
            backend, kind, flags = package.target(arch, 32)
            self.assertEqual((backend, kind, flags[-1]), ("cuda", "cubin", "-arch=" + arch))
            with self.assertRaises(ValueError):
                package.target(arch, 64)
        for arch in ("sm_60", "sm_90a", "sm_120a", "sm_086", "sm_256", "gfx9999", "gfx942:xnack"):
            for width in (32, 64):
                with self.assertRaises(ValueError):
                    package.target(arch, width)
        for arch in ("gfx90a", "gfx942:sramecc+:xnack-", "gfx950", "gfx1030", "gfx1100", "gfx1201"):
            width = 64 if arch.startswith("gfx9") else 32
            backend, kind, flags = package.target(arch, width)
            self.assertEqual((backend, kind, flags[-1]), ("hip", "hsaco", "--offload-arch=" + arch))
            with self.assertRaises(ValueError):
                package.target(arch, 96 - width)

    def test_spills_refused_even_when_limits_are_increased(self):
        for backend, fields in (("cuda", ("spillStoreBytes", "spillLoadBytes")), ("hip", ("sgprSpills", "vgprSpills"))):
            resources = dict.fromkeys(package.RESOURCE_KEYS[backend], 0)
            resources.update(laneWidth=32, dynamicStack=None if backend == "cuda" else False)
            limits = dict(resources)
            del limits["laneWidth"]
            if backend == "cuda":
                del limits["dynamicStack"]
            package.validate_resources(backend, 32, limits, resources)
            for field in fields:
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "spills"):
                    package.validate_resources(backend, 32, {**limits, field: 1}, {**resources, field: 1})


class OfflineCudaTests(unittest.TestCase):
    def inspect(self, report=REPORT, count=2, rows=ROWS):
        with patch.object(metadata, "check_cuda_elf") as check, patch.object(metadata, "elf_section_rows", return_value=rows):
            result = metadata.cuda_offline_parameters(b"image", "sm_86", "sum", count, report)
            check.assert_called_once_with(b"image", "sum", "sm_86")
            return result

    def test_selects_exact_entry_sorts_and_preserves_padding(self):
        self.assertEqual(self.inspect(), [{"offset": 0, "size": 4}, {"offset": 8, "size": 8}])

    def test_missing_ambiguous_wrong_target_or_count(self):
        for report in [REPORT.replace(SECTION, ""), REPORT + SECTION, REPORT.replace("sm=86", "sm=89")]:
            with self.subTest(report=report), self.assertRaises(ValueError):
                self.inspect(report)
        for count in (1, 3):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.inspect(count=count)
        for rows in [ROWS[1:], ROWS + ROWS[:1], ROWS + ROWS[1:]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.inspect(rows=rows)

    def test_rejects_bad_slot_or_inconsistent_extent(self):
        for second in ("", slot(0, 8, 8), slot(2, 8, 8), slot(1, 0, 8), slot(1, 8, 0), slot(1, 8, 4),
                       slot(1, 8, 8).replace("Offset", "Other"), slot(1, 8, 8).replace("CBANK", "UNKNOWN"),
                       slot(1, 8, 8) + slot(1, 8, 8), slot(1, 8, 8) + "Ordinal : 0x2\n"):
            with self.subTest(second=second), self.assertRaises(ValueError):
                self.inspect(REPORT.replace(slot(1, 8, 8), second))


def elf(machine, osabi, abi, flags, sections):
    """Build a little-endian ELF64 section table for metadata inspection only."""
    data = bytearray(64)
    names = bytearray(b"\0")
    headers = [bytes(64)]

    def section(name, kind, payload, info=0):
        data.extend(bytes(-len(data) % 8))
        headers.append(struct.pack("<IIQQQQIIQQ", len(names), kind, 0, 0, len(data),
                                   len(payload), 0, info, 8, 0))
        data.extend(payload)
        names.extend(name + b"\0")

    for row in sections:
        section(*row)
    section(b".shstrtab", 3, bytes(names) + b".shstrtab\0")
    data.extend(bytes(-len(data) % 8))
    struct.pack_into("<16sHHIQQQIHHHHHH", data, 0, b"\x7fELF\x02\x01\x01" + bytes([osabi, abi]),
                     2 if machine == 190 else 3, machine, 1, 0, 0, len(data),
                     flags, 64, 0, 0, 64, len(headers), len(headers) - 1)
    return bytes(data) + b"".join(headers)


def note(vendor, kind, payload):
    return (struct.pack("<III", len(vendor), len(payload), kind)
            + vendor + bytes(-len(vendor) % 4) + payload + bytes(-len(payload) % 4))


def cubin(sm, abi=8, *, flags=None, arch=None, accelerated=False, compat=True, cuinfo=None):
    if flags is None:
        flags = sm | 0x500 | (sm << 16) if abi == 7 else 0x06000000 | (sm << 8) | (4 if sm < 100 else 2)
    command = f"ptxas -arch {arch or f'sm_{sm}'} -m 64".encode("ascii")
    tk = struct.pack("<6I", 2, 0, 0, 6, 11, 14) + b"ptxas\x0013.0\x0088\x00" + command + b"\x00"
    vendor = b"NVIDIA Corp\0"
    sections = [(b".text.sum", 1, b"x"), (b".nv.info.sum", 0x70000000, b"x", 1),
                (b".note.nv.tkinfo", 7, note(vendor, 2000, tk))]
    if abi == 8:
        cu = struct.pack("<HHI", 2, sm if cuinfo is None else cuinfo, 0)
        sections.append((b".note.nv.cuinfo", 7, note(vendor, 1000, cu)))
    if sm >= 90 and abi == 8 and compat:
        sections.append((b".nv.compat", 0x70000086, struct.pack("<BBH", 2, 9, accelerated)))
    return elf(190, 51, abi, flags, sections)


def hsaco(flags, target):
    # MessagePack fixmap/fixarray and str8, with one entry and no arguments.
    def string(value):
        return bytes([0xD9, len(value)]) + value.encode("ascii")

    width = 64 if "-gfx9" in target else 32
    kernel = (b"\x88" + string(".name") + string("sum") + string(".symbol") + string("sum.kd")
              + string(".args") + b"\x90" + string(".vgpr_count") + b"\x08" + string(".sgpr_count") + b"\x10"
              + string(".private_segment_fixed_size") + b"\x00" + string(".group_segment_fixed_size") + b"\x00"
              + string(".wavefront_size") + bytes([width]))
    payload = b"\x82" + string("amdhsa.target") + string(target) + string("amdhsa.kernels") + b"\x91" + kernel
    return elf(224, 64, 4, flags, [(b".note", 7, note(b"AMDGPU\0", 32, payload))])


class CommunityBinaryTargets(unittest.TestCase):
    def test_cuda_target_and_entry(self):
        for sm in (70, 75, 80, 86, 87, 89, 90, 100, 120, 121):
            for abi in ([7, 8] if sm < 100 else [8]):
                with self.subTest(sm=sm, abi=abi):
                    report = REPORT.replace("sm=86", f"sm={sm}").replace("ABI=8", f"ABI={abi}")
                    actual = metadata.cuda_offline_parameters(cubin(sm, abi), f"sm_{sm}", "sum", 2, report)
                    self.assertEqual(actual, [{"offset": 0, "size": 4}, {"offset": 8, "size": 8}])

    def test_cuda_binary_disagreements(self):
        for target, image in [
            ("sm_60", cubin(60)), ("sm_69", cubin(69)), ("sm_086", cubin(86)),
            ("sm_100", cubin(100, 7)), ("sm_86", cubin(86, 6)),
            ("sm_86", cubin(86)[:4] + b"\x01" + cubin(86)[5:]),  # ELF32
            ("sm_86", cubin(86)[:18] + b"\xe0" + cubin(86)[19:]),  # EM_AMDGPU
            ("sm_80", cubin(86)), ("sm_120", cubin(100)), ("sm_86", cubin(86, flags=0x06005004)),
            ("sm_86", cubin(86, 7, flags=0x560556 | 0x800)), ("sm_100", cubin(100, flags=0x06006404)),
            ("sm_90", cubin(90, arch="sm_89")), ("sm_90", cubin(90, cuinfo=89)),
            ("sm_120", cubin(120, compat=False)), ("sm_120", cubin(120, accelerated=True)),
            ("sm_90", cubin(90, arch="sm_90a", accelerated=True)),
            ("sm_90a", cubin(90, arch="sm_90a", accelerated=True)),
            ("sm_120a", cubin(120, arch="sm_120a", accelerated=True)),
        ]:
            with self.subTest(target=target), self.assertRaises(ValueError):
                metadata.check_cuda_elf(image, "sum", target)
        with self.assertRaises(ValueError):
            metadata.check_cuda_elf(cubin(80), "sumOther", "sm_80")

    def test_amdhsa_machines_and_target_spellings(self):
        # Independent ELF machine values and ISA spellings, including leading zeroes.
        for chip, mach, isa in [
            ("gfx900", 0x2C, "9.00"), ("gfx902", 0x2D, "9.02"), ("gfx904", 0x2E, "9.04"),
            ("gfx906", 0x2F, "9.06"), ("gfx908", 0x30, "9.08"), ("gfx909", 0x31, "9.09"),
            ("gfx90a", 0x3F, "9.0a"), ("gfx90c", 0x32, "9.0c"), ("gfx942", 0x4C, "9.42"),
            ("gfx950", 0x4F, "9.50"), ("gfx1010", 0x33, "10.10"), ("gfx1011", 0x34, "10.11"),
            ("gfx1012", 0x35, "10.12"), ("gfx1013", 0x42, "10.13"), ("gfx1030", 0x36, "10.30"),
            ("gfx1031", 0x37, "10.31"), ("gfx1032", 0x38, "10.32"), ("gfx1033", 0x39, "10.33"),
            ("gfx1034", 0x3E, "10.34"), ("gfx1035", 0x3D, "10.35"), ("gfx1036", 0x45, "10.36"),
            ("gfx1100", 0x41, "11.00"), ("gfx1101", 0x46, "11.01"), ("gfx1102", 0x47, "11.02"),
            ("gfx1103", 0x44, "11.03"), ("gfx1150", 0x43, "11.50"), ("gfx1151", 0x4A, "11.51"),
            ("gfx1152", 0x55, "11.52"), ("gfx1153", 0x58, "11.53"), ("gfx1200", 0x48, "12.00"),
            ("gfx1201", 0x4E, "12.01"), ("gfx1250", 0x49, "12.50"),
            ("gfx90a:xnack+", 0x33F, "9.0a"), ("gfx908:sramecc-", 0x830, "9.08"),
            ("gfx942:sramecc+:xnack-", 0xE4C, "9.42"), ("gfx942:sramecc-:xnack+", 0xB4C, "9.42"),
        ]:
            for prefix in ("amdgcn-amd-amdhsa--", f"amdgpu{isa}-amd-amdhsa-unknown-"):
                with self.subTest(chip=chip, prefix=prefix):
                    result = metadata.inspect_hip(hsaco(mach, prefix + chip), chip, "sum")
                    self.assertEqual(result["resources"]["laneWidth"], 64 if chip.startswith("gfx9") else 32)

    def test_amdhsa_binary_disagreements(self):
        chip = "gfx942:sramecc+:xnack-"
        legacy = "amdgcn-amd-amdhsa--"
        current = "amdgpu9.42-amd-amdhsa-unknown-"
        for flags, triple in [
            (0xE4D, current + chip), (0xF4C, legacy + chip), (0xA4C, current + chip),
            (0xD4C, legacy + chip), (0x64C, current + chip),  # XNACK_ANY / SRAMECC_ANY
            (0xE4C, legacy + "gfx942"), (0xE4C, current + "gfx942:sramecc+:xnack+"),
            (0xE4C, legacy + "gfx942:sramecc-:xnack-"), (0xE4C, current.replace("9.42", "9.40") + chip),
            (0xE4C, current + chip + " "), (0x3F, legacy + "gfx90a"),
        ]:
            with self.subTest(flags=flags, triple=triple), self.assertRaises(ValueError):
                metadata.inspect_hip(hsaco(flags, triple), chip, "sum")
        for flags in (0x14C, 0x44C, 0x54C, 0x104C):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                metadata.inspect_hip(hsaco(flags, legacy + "gfx942"), "gfx942", "sum")
        for bad in ("gfx9999", "gfx942:xnack-:sramecc+", "gfx942:sramecc+:xnack-:xnack-"):
            self.assertIsNone(metadata.hip_target_flags(bad))
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                metadata.inspect_hip(hsaco(0xE4C, legacy + bad), bad, "sum")
        with self.assertRaises(ValueError):
            metadata.inspect_hip(hsaco(0xE4C, legacy + chip), chip, "sumOther")


if __name__ == "__main__":
    unittest.main()
