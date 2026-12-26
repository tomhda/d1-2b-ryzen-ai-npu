"""Build the optional Windows d1 FastFlowLM bridge in a separate runtime directory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

if __package__:
    from .msvc_env import compiler_environment
else:
    from msvc_env import compiler_environment

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "flm": "ROCm/FastFlowLM/f7680d64e5552c005ae5a3308706303f95a4425e",
    "xrt": "Xilinx/XRT/77c7088d804602a53c3eb489b9cb37b709bcd751",
}
ARCHIVE_URL = ("https://github.com/tomhda/d1-2b-ryzen-ai-npu/releases/download/"
               "v0.3.0/d1-fastflow-0.3.0-windows-x64.zip")
ARCHIVE_SHA256 = "3c01bf4c9f8c4a66c06abaf891d1bf5697fec3be36fda2a2d89f86e508beb46f"
WEIGHTS = {
    "config.json": "06d1ed34cfe84553fd856595bae2475b89b367380a4c75d92daf597c69d3cbd3",
    "model.q4nx": "92cb346a13f9441e77e802e0b389dba43ec29fed4b072431b082fb8536f5421b",
    "vision_weight.q4nx": "1189dfec8bbdece0c9c6c0a93d6117441bf7bbe4a8d413eddfcb39a99e9da9df",
}


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


def fetch(work, line):
    digest, filename = line.split()
    repo, relative = filename.split("/", 1)
    url = f"https://raw.githubusercontent.com/{SOURCES[repo]}/{relative}"
    dest = work / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=60) as response, dest.open("wb") as output:
        shutil.copyfileobj(response, output)
    verify(dest, digest)


def compile_bridge(work, env, *, optimized_host=False, short=False, medium=False):
    compiler_path = next(v for k, v in env.items() if k.upper() == "PATH")

    def run(name, *args):
        exe = shutil.which(name, path=compiler_path)
        if not exe:
            raise RuntimeError(f"Missing {name} in the MSVC environment")
        subprocess.run([exe, "/nologo", *args], cwd=work, env=env, check=True)

    deps = work / "flm/.github/windows-deps"
    headers = work / "xrt/src/runtime_src/core/include"
    shutil.copyfile(deps / "xrt_version.h", headers / "xrt/detail/version.h")
    run("lib.exe", "/machine:x64", f"/def:{deps / 'xrt_coreutil.def'}", "/out:xrt_coreutil.lib")
    flags = ["/utf-8", "/EHsc", "/std:c++20", "/O2", "/DNDEBUG", "/D__WINDOWS__",
             "/Zc:__cplusplus", "/D_CRT_SECURE_NO_WARNINGS", "/DWIN32_LEAN_AND_MEAN",
             "/DDEBUG_LEVEL=0", f"/I{headers}"]
    if optimized_host:
        if __package__:
            from .fastflow_host import compile_host
        else:
            from fastflow_host import compile_host
        compile_host(run, work, flags, short=short, medium=medium)
        return
    run("cl.exe", *flags, "/arch:AVX2", "/MD", "/LD", "/Iflm/src/include",
        ROOT / "native/fastflow.cpp", "/link", "/Brepro", "/LIBPATH:flm/src/lib/xrt",
        "xrt_coreutil.lib", "lfm3_npu.lib", "q4_npu_eXpress.lib", "/OUT:d1_fastflow.dll")


def verify_short(directory, *, rows=128):
    """Check a pinned control packet and its exact compiled kernel payload."""
    if rows == 128:
        name, length = "short", 235195
        packet = "506e779f757cdaeaf9e05b9f09a854d5cf3cd8b8a56db73d4934eca951f4cf3f"
        payload = "40e77a9ad90c6c7db44cac5f628a2f2b27e1edef9374947492498ddc83c46187"
    elif rows == 256:
        name, length = "mid", 245947
        packet = "717acae99cbb687aa088bbb8cae862c83106e554ec735e2b3e5477209286613d"
        payload = "949e2c2aba9d680a8a9d2eb6aab3e7ab46a342b032168c47adeb12af4c48ab57"
    else:
        raise ValueError("Expected 128 or 256 rows")
    verify(directory / f"{name}.switches", packet)
    path = directory / f"{name}.xclbin"
    data = bytearray(path.read_bytes())
    # Only the IDs and timestamps vary between builds of this exact XRT image.
    # Ignore them in the comparison copy, including their trailing JSON copies.
    # Both XRT images have the same trailer relative to the end.
    if (len(data) != length or data[-2776:-2760] != data[296:304].hex().encode()
            or data[-2745:-2735] != str(int.from_bytes(data[312:320], "little")).encode()
            or data[-2585:-2553] != data[416:432].hex().encode()):
        raise ValueError(f"Unexpected {name} xclbin metadata in {path}")
    for offset, size in ((296, 8), (312, 8), (416, 16), (-5307, 16),
                         (-2776, 16), (-2745, 10), (-2585, 32)):
        data[offset:offset + size] = bytes(size)
    if hashlib.sha256(data).hexdigest() != payload:
        raise ValueError(f"Unexpected {name} xclbin payload in {path}")


def install_prebuilt(root, source):
    """Verify the pinned release before extraction. Never overwrite an existing build."""
    target = root / "native"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        archive = work / "runtime.zip"
        if source == "download":
            with urlopen(ARCHIVE_URL, timeout=60) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output)
        else:
            shutil.copyfile(source, archive)
        verify(archive, ARCHIVE_SHA256)
        with ZipFile(archive) as bundle:
            bundle.extractall(work)
        stage = work / "native"
        verify_short(stage / "xclbins/D1-Omni-2B-NPU2")
        verify_short(stage / "xclbins/D1-Omni-2B-NPU2", rows=256)
        if target.exists():
            for file in stage.rglob("*"):
                if file.is_file():
                    dest = target / file.relative_to(stage)
                    if not dest.is_file() or dest.read_bytes() != file.read_bytes():
                        raise FileExistsError(f"Different build in {target}. Use a new runtime directory.")
        else:
            stage.rename(target)
    print(f"Verified prebuilt runtime in {target}")


def build(root, *, optimized_host=False, short_kernel=None, medium_kernel=None, prebuilt=None):
    if medium_kernel is not None:
        if short_kernel is None or prebuilt is not None:
            raise ValueError("--medium-kernel requires a source build with --short-kernel")
        verify_short(medium_kernel, rows=256)
        if (root / "native").exists():
            raise FileExistsError("Use a new runtime directory for the experimental medium kernel")
    if short_kernel is not None:
        verify_short(short_kernel)
        optimized_host = True
    if not str(root).isascii():
        raise ValueError("Use an ASCII runtime path for FastFlowLM")
    for name, sha in WEIGHTS.items():
        verify(root / "D1-2B-NPU2" / name, sha)
    if prebuilt is not None:
        return install_prebuilt(root, prebuilt)
    env = compiler_environment()
    target = root / "native"
    lines = Path(__file__).with_name("fastflow.sha256").read_text(encoding="ascii").splitlines()
    if optimized_host:
        lines.extend(Path(__file__).with_name("fastflow_host.sha256").read_text(encoding="ascii").splitlines())
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        print(f"Fetching {len(lines)} pinned build inputs from GitHub", flush=True)
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(lambda line: fetch(work, line), lines))
        compile_bridge(work, env, optimized_host=optimized_host, short=short_kernel is not None,
                       medium=medium_kernel is not None)
        stage = work / "native"
        (stage / "bin").mkdir(parents=True)
        shutil.copyfile(work / "d1_fastflow.dll", stage / "bin/d1_fastflow.dll")
        for dll in (work / "flm/src/lib/xrt").glob("*.dll"):
            shutil.copyfile(dll, stage / "bin" / dll.name)
        shutil.copytree(work / "flm/src/xclbins", stage / "xclbins")
        if short_kernel is not None:
            folder = stage / "xclbins/D1-Omni-2B-NPU2"
            for name in ("short.xclbin", "short.switches"):
                shutil.copyfile(short_kernel / name, folder / name)
            verify_short(folder)
            if medium_kernel is not None:
                for name in ("mid.xclbin", "mid.switches"):
                    shutil.copyfile(medium_kernel / name, folder / name)
                verify_short(folder, rows=256)
        if not target.exists():
            stage.rename(target)
        else:
            # Keep the dependency directory and any verified short pair in place.
            short = Path("xclbins/D1-Omni-2B-NPU2/short.xclbin")
            pair = (short, short.with_suffix(".switches"))
            bridge = Path("bin/d1_fastflow.dll")
            for file in stage.rglob("*"):
                relative = file.relative_to(stage)
                if file.is_file() and relative != bridge and relative not in pair:
                    verify(target / relative, hashlib.sha256(file.read_bytes()).hexdigest())
            if short_kernel is not None:
                if not any((target / name).exists() for name in pair):
                    for name in pair:
                        (stage / name).rename(target / name)
                verify_short((target / short).parent)
            (stage / bridge).replace(target / bridge)
    print(f"Built {target / 'bin/d1_fastflow.dll'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path, help="Parent directory of D1-2B-NPU2")
    parser.add_argument("--optimized-host", action="store_true",
                        help="Build the d1 engine from pinned sources with AVX-512 host optimizations")
    parser.add_argument("--short-kernel", type=Path,
                        help="Enable the optimized host and short kernels from tools/build_short_kernel.py")
    parser.add_argument("--medium-kernel", type=Path,
                        help="Add the 256-row kernel and long-text optimizations to a new --short-kernel build")
    parser.add_argument("--prebuilt", nargs="?", const="download", metavar="ZIP",
                        help="Install the pinned AVX-512 build with the 128-row kernel from GitHub or a local ZIP")
    args = parser.parse_args()
    if args.medium_kernel is not None and args.short_kernel is None:
        parser.error("--medium-kernel requires --short-kernel")
    if args.prebuilt is not None and (args.optimized_host or args.short_kernel is not None):
        parser.error("--prebuilt cannot be combined with source build options")
    build(args.runtime.resolve(), optimized_host=args.optimized_host, short_kernel=args.short_kernel,
          medium_kernel=args.medium_kernel, prebuilt=args.prebuilt)
