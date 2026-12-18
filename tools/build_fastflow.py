"""Build the optional Windows d1 FastFlowLM bridge in a separate runtime directory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

if __package__:
    from .msvc_env import compiler_environment
else:
    from msvc_env import compiler_environment

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "flm": "ROCm/FastFlowLM/f7680d64e5552c005ae5a3308706303f95a4425e",
    "xrt": "Xilinx/XRT/77c7088d804602a53c3eb489b9cb37b709bcd751",
}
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


def compile_bridge(work, env):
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
    run("cl.exe", "/utf-8", "/EHsc", "/std:c++20", "/O2", "/arch:AVX2", "/MD", "/LD",
        "/DNDEBUG", "/D__WINDOWS__", "/Zc:__cplusplus", "/D_CRT_SECURE_NO_WARNINGS",
        "/DWIN32_LEAN_AND_MEAN", "/DDEBUG_LEVEL=0", "/Iflm/src/include", f"/I{headers}",
        ROOT / "native/fastflow.cpp", "/link", "/Brepro", "/LIBPATH:flm/src/lib/xrt",
        "xrt_coreutil.lib", "lfm3_npu.lib", "q4_npu_eXpress.lib", "/OUT:d1_fastflow.dll")


def build(root):
    if not str(root).isascii():
        raise ValueError("Use an ASCII runtime path for FastFlowLM")
    env = compiler_environment()
    for name, sha in WEIGHTS.items():
        verify(root / "D1-2B-NPU2" / name, sha)
    target = root / "native"
    lines = Path(__file__).with_name("fastflow.sha256").read_text(encoding="ascii").splitlines()
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        print(f"Fetching {len(lines)} pinned build inputs from GitHub", flush=True)
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(lambda line: fetch(work, line), lines))
        compile_bridge(work, env)
        stage = work / "native"
        (stage / "bin").mkdir(parents=True)
        shutil.copyfile(work / "d1_fastflow.dll", stage / "bin/d1_fastflow.dll")
        for dll in (work / "flm/src/lib/xrt").glob("*.dll"):
            shutil.copyfile(dll, stage / "bin" / dll.name)
        shutil.copytree(work / "flm/src/xclbins", stage / "xclbins")
        if not target.exists():
            stage.rename(target)
        else:
            # Only replace our bridge. Never move a running engine's dependency directory.
            bridge = Path("bin/d1_fastflow.dll")
            for file in stage.rglob("*"):
                relative = file.relative_to(stage)
                if file.is_file() and relative != bridge:
                    verify(target / relative, hashlib.sha256(file.read_bytes()).hexdigest())
            (stage / bridge).replace(target / bridge)
    print(f"Built {target / 'bin/d1_fastflow.dll'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path, help="Parent directory of D1-2B-NPU2")
    build(parser.parse_args().runtime.resolve())
