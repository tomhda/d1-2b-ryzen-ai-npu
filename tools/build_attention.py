"""Build the d1-2B attention and SwiGLU operators with the Ryzen AI 1.8.0 SDK."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from onnx import helper as h, TensorProto
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "d1npu2/bin/win_amd64/d1_attention.dll"


def tile_graph():
    """Output a small single-threaded CPU graph to embed in the DLL."""
    def matrix(name, rows):
        return h.make_tensor_value_info(name, TensorProto.FLOAT, [rows, 128])

    graph = h.make_graph(
        [
            h.make_node("Gemm", ["q", "k", "mask"], ["scores"], alpha=0.0883883461356163, transB=1),
            h.make_node("Softmax", ["scores"], ["prob"], axis=-1),
            h.make_node("MatMul", ["prob", "v"], ["out"]),
        ],
        "attention",
        [matrix("q", "rows"), matrix("k", "length"), matrix("v", "length"),
         h.make_tensor_value_info("mask", TensorProto.FLOAT, ["rows", "length"])],
        [matrix("out", "rows")],
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10)


def window_graph():
    """One KV group, with up to 256 previous tokens in its cache."""
    def value(name, shape, dtype=TensorProto.FLOAT):
        return h.make_tensor_value_info(name, dtype, shape)

    node = h.make_node(
        "GroupQueryAttention", ["q", "k", "v", "pk", "pv", "last", "total"],
        ["out", "key", "val"], domain="com.microsoft", num_heads=4, kv_num_heads=1,
        do_rotary=0, rotary_interleaved=0, local_window_size=256, scale=0.0883883461356163,
        softcap=0.0, smooth_softmax=-1, qk_output=0, k_quant_type="NONE", v_quant_type="NONE",
    )
    graph = h.make_graph(
        [node], "window",
        [value("q", [1, "r", 512]), value("k", [1, "r", 128]), value("v", [1, "r", 128]),
         value("pk", [1, 1, "past", 128]), value("pv", [1, 1, "past", 128]),
         value("last", [1], TensorProto.INT32), value("total", [], TensorProto.INT32)],
        [value("out", [1, "r", 512]), value("key", [1, 1, "t", 128]), value("val", [1, 1, "t", 128])],
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)],
                        ir_version=10)


def compiler_environment():
    if os.environ.get("VSCMD_ARG_TGT_ARCH") == "x64" and shutil.which("cl.exe"):
        return dict(os.environ)
    finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not finder.is_file():
        raise RuntimeError("Install Visual Studio C++ x64 Build Tools with a Windows SDK")
    vs = subprocess.check_output(
        [finder, "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
         "-property", "installationPath", "-utf8"], encoding="utf-8",
    ).strip()
    setup = Path(vs) / "VC/Auxiliary/Build/vcvars64.bat"
    if not vs or not setup.is_file():
        raise RuntimeError("Visual Studio x64 C++ tools not found")
    # Capture the compiler environment only for the build subprocess.
    out = subprocess.check_output(
        'cmd.exe /d /u /c call "%D1_VCVARS%" >nul && set',
        env=dict(os.environ, D1_VCVARS=str(setup)),
    ).decode("utf-16le")
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line and not line.startswith("="))


def build():
    sdk = Path(os.environ.get("RYZEN_AI_DIR", "C:/Program Files/RyzenAI/1.8.0"))
    if sdk.name.lower() == "deployment":
        sdk = sdk.parent
    headers = sdk / "onnxruntime/include/onnxruntime/core/session"
    api = headers / "onnxruntime_c_api.h"
    if (not (headers / "onnxruntime_cxx_api.h").is_file() or not ort.__version__.startswith("1.27.")
            or not api.is_file() or "#define ORT_API_VERSION 27" not in api.read_text(encoding="utf-8").splitlines()):
        raise RuntimeError("Run this script with Ryzen AI 1.8.0 and its ONNX Runtime 1.27 SDK headers")
    env = compiler_environment()
    path = next(value for key, value in env.items() if key.upper() == "PATH")
    compiler = shutil.which("cl.exe", path=path)
    if not compiler:
        raise RuntimeError("Cannot find the MSVC compiler")
    LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LIBRARY.parent) as tmp:
        work = Path(tmp)
        for name, graph in [("tile", tile_graph()), ("window", window_graph())]:
            data = graph.SerializeToString()
            (work / f"{name}_model.inc").write_text(",".join(map(str, data)), encoding="ascii")
        subprocess.run(
            [compiler, "/nologo", "/utf-8", "/std:c++17", "/EHsc", "/O2",
             "/LD", "/MD", f"/I{headers}", f"/I{work}", str(ROOT / "native/packed_attention.cpp"),
             f"/Fe:{LIBRARY.name}", "/link", "/Brepro"],
            env=env, cwd=work, check=True,
        )
        (work / LIBRARY.name).replace(LIBRARY)
    print(f"Built {LIBRARY} for ONNX Runtime {ort.__version__}")


if __name__ == "__main__":
    build()
