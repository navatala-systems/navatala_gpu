# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed Community package tool on the selected SDK without a device."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(tool, sdk, target, consumer=None):
    cuda = target.startswith("sm_")
    compiler = sdk / "bin" / ("nvcc" if cuda else "hipcc")
    switches = ["--compiler", compiler]
    if cuda:
        switches += ["--cuobjdump", sdk / "bin/cuobjdump", "--architecture", target]
    limits = (dict(registers=128, spillLoadBytes=0, spillStoreBytes=0, stackBytes=0) if cuda else
              dict(vgpr=256, sgpr=106, vgprSpills=0, sgprSpills=0, dynamicStack=False))
    limits.update(sharedBytes=0, localBytes=0)
    header = b'#define VALUE 42u\n'
    source = ('' if cuda else '#include <hip/hip_runtime.h>\n') + (
        '#include "value.h"\nextern "C" __global__ void store(unsigned *dst) { *dst = VALUE; }\n')
    arg = dict(name="dst", ordinal=0, role=2, access=1, memoryKind=0, required=True,
               minimumBytes=4, maximumBytes=4, alignment=4, paramsLayout="", scalarCount=0,
               scalarBytes=0, kind="buffer", offset=0, size=8)
    module = dict(id="store", entry="store", arguments=[arg], source="store.cpp", limits=limits,
                  includes=[dict(name="value.h", sha256=sha(header))])
    spec = dict(packageId="test", architecture=target, laneWidth=64 if target.startswith("gfx9") else 32,
                projectionSha256=sha(source.encode()), modules=[module])

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def run(*args, refuse=False):
            result = subprocess.run([tool, *args], cwd=root, text=True, capture_output=True, timeout=120)
            if result.returncode != int(refuse) or (refuse and "Community package refused" not in result.stderr):
                raise AssertionError(result)
            return result.stdout.strip()

        (root / "store.cpp").write_text(source)
        (root / "value.h").write_bytes(header)
        path = root / "spec.json"
        path.write_text(json.dumps(spec))
        digest = run("build", path, "out", *switches)
        out = root / "out"
        manifest_path = out / "manifest.json"
        checksum_path = out / "manifest.sha256"
        manifest = manifest_path.read_bytes()
        checksum = (digest + "\n").encode("ascii")
        assert sha(manifest) == digest and checksum_path.read_bytes() == checksum
        record = json.loads(manifest)
        assert "dependencies" not in record
        artifact = out / record["modules"][0]["file"]
        assert artifact.name == ("store.cubin" if cuda else "store.co")
        assert set(out.iterdir()) == {manifest_path, checksum_path, artifact}

        def verify(*args, refuse=False):
            command = ["--package", "out", *args]
            run("verify", *command, refuse=refuse)
            if consumer is not None:
                result = subprocess.run([consumer, *command], cwd=root, text=True, capture_output=True, timeout=30)
                if result.returncode != int(refuse) or (refuse and not result.stderr.strip()):
                    raise AssertionError(result)
                if not refuse:
                    expected = f"mode=community uncertified manifest_sha256={sha(manifest_path.read_bytes())}"
                    assert expected in result.stdout, result
                    assert f"architecture={target} lane_width={spec['laneWidth']} images=1" in result.stdout, result

        verify()
        verify("--architecture", target, "--manifest-sha256", digest)
        run("verify", "out", "--manifest-sha256", digest)
        verify("--manifest-sha256", "0" * 64, refuse=True)
        other = ("sm_80" if target != "sm_80" else "sm_86") if cuda else (
            "gfx1030" if target != "gfx1030" else "gfx1032")
        verify("--architecture", other, refuse=True)

        image = artifact.read_bytes()
        orphan = out / ("extra.cubin" if cuda else "extra.co")
        orphan.write_bytes(image)
        verify(refuse=True)
        orphan.unlink()
        artifact.write_bytes(image + b"x")
        verify(refuse=True)
        artifact.unlink()
        verify(refuse=True)
        artifact.write_bytes(image)

        checksum_path.unlink()
        verify(refuse=True)
        checksum_path.write_bytes(checksum.rstrip())
        verify(refuse=True)
        checksum_path.write_bytes(checksum)
        manifest_path.write_bytes(manifest.replace(b'"test"', b'"changed"'))
        verify(refuse=True)

        # Even with a matching local checksum a different architecture cannot
        # describe this binary. Use an alternate target of the same lane width.
        if target.startswith("gfx9"):
            other = "gfx942:sramecc+:xnack-" if target.startswith("gfx90a") else "gfx90a:sramecc+:xnack-"
        swapped = manifest.replace(target.encode(), other.encode())
        manifest_path.write_bytes(swapped)
        checksum_path.write_bytes((sha(swapped) + "\n").encode("ascii"))
        verify(refuse=True)
        if not cuda:
            alias = artifact.with_suffix(".hsaco")
            artifact.rename(alias)
            legacy = manifest.replace(artifact.name.encode(), alias.name.encode())
            manifest_path.write_bytes(legacy)
            checksum_path.write_bytes((sha(legacy) + "\n").encode("ascii"))
            verify()
            alias.rename(artifact)
        manifest_path.write_bytes(manifest)
        checksum_path.write_bytes(checksum)
        verify()

        def deny():
            path.write_text(json.dumps(spec))
            run("build", path, "bad", *switches, refuse=True)
            assert not (root / "bad").exists()

        arg["offset"] = 8
        deny()
        arg["offset"] = 0
        key = "registers" if cuda else "vgpr"
        original, limits[key] = limits[key], 0
        deny()
        limits[key] = original
        (root / "value.h").write_bytes(b"changed")
        deny()
        print("PASS installed Community build, direct verification and refusals", target)


if __name__ == "__main__":
    tool, backend, sdk = sys.argv[1:4]
    consumer = Path(sys.argv[4]).resolve() if len(sys.argv) > 4 else None
    for target in {
        "HIP": ["gfx90a:sramecc+:xnack-", "gfx942:sramecc+:xnack-", "gfx1030", "gfx1032", "gfx1100", "gfx1201"],
        "CUDA": ["sm_80", "sm_86", "sm_89", "sm_90", "sm_120"],
    }[backend]:
        check(Path(tool).resolve(), Path(sdk).resolve(), target, consumer)
