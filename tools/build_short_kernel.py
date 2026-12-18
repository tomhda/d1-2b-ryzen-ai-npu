"""Build the experimental d1-2B 128-row NPU kernel with FastFlowLM's Linux toolchain."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile

if __package__:
    from .build_fastflow import fetch, verify_short
else:
    from build_fastflow import fetch, verify_short


# AMD's aie-build image for toolchain.lock + Dockerfile hash 578bf8ecdf2b1be0.
IMAGE = "ghcr.io/rocm/fastflowlm/aie-build@sha256:5908fcff176ff1c12ef1abed1bfba7c929e48aefc99e9c822f25597b43edd0ee"
UNIT = "dequant_mm_bfp16_acc16_512x1024"


def specialize(unit):
    """Specialize the TEXT_W16 unit for 32 rows per core and even K-slice counts."""
    graph = unit / "iron/dequant_mm_aie.py"
    tile = unit / "iron/dequant_mm_tile.py"
    kernel = unit / "kernel/dequant_mm_acc16.h"

    # A 32x128 bf16 accumulator needs 8 KiB. Two 18,688-byte weight buffers
    # fit in [27776, 65152) and leave the original RTP addresses untouched.
    s = graph.read_text(encoding="utf-8").replace("m_core = 128", "m_core = 32")
    s = s.replace("data_ty('w_ty', (w_bytes,),", "data_ty('w_ty', (2 * w_bytes,),")
    graph.write_text(s, encoding="utf-8", newline="\n")

    s = tile.read_text(encoding="utf-8").replace("V_W_ADDR = 46464", "V_W_ADDR = 27776")
    s = s.replace("lock_id = 2, init = 1 if vision else 2", "lock_id = 2, init = 2")
    s = s.replace("lock_id = 4, init = 4", "lock_id = 4, init = 1")
    s = s.replace("dest = block[4], chain = block[5]", "dest = block[4], chain = block[6]")
    # Alternate the two weight descriptors. One 32-row output chunk per core.
    start = s.index("        with block[4]:")
    end = s.index("def dequant_mm_tile", start)
    s = s[:start] + '''        for index in range(2):
            with block[4 + index]:
                lock_acquire(locks["qw_prod"], 1)
                dma_bd_compat(qw, offset = index * mctx.w_bytes, len = mctx.w_bytes)
                lock_release(locks["qw_cons"], 1)
                aie.next_bd(block[5 - index])
        with block[6]:
            aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 0, dest = block[7], chain = block[8])
        with block[7]:
            lock_acquire(locks["y_cons"], 1)
            dma_bd_compat(y_acc, offset = 0, len = y_chunk)
            lock_release(locks["y_prod"], 1)
            aie.next_bd(block[7])
        with block[8]:
            aie.EndOp()


''' + s[end:]
    tile.write_text(s, encoding="utf-8", newline="\n")

    # K = 2048 or 7680. Both use an even number of 256-wide slices, so each
    # call starts on descriptor 0. Reuse the original compute and rounding.
    s = kernel.read_text(encoding="utf-8").replace("M8_GROUPS = 16;", "M8_GROUPS = 4;")
    begin = s.index("mm_acc16_w16(")
    # In the wide kernel the first 128 rows are all on the even core. On
    # the short kernel odd cores also process them. Keep the same K-half
    # accumulation order on both cores, including rows 32..63 and 96..127.
    s = s[:begin] + s[begin:].replace(
        "w_first = EVEN ? w_e : w_o, *w_second = EVEN ? w_o : w_e",
        "w_first = w_e, *w_second = w_o",
    ).replace("x_first = EVEN ? 0 : 16 * TILE_BYTES", "x_first = 0")
    start = s.index("    const uint8 *wh[8];", begin)
    s = s[:start] + s[s.index("    const bf16 *bias", start):]
    i = s.index("        _lock_acquire(w_cons_lock, 1);", begin)
    s = s[:i] + '''        const int offset = (k & 1) * 18688;
        const uint8 *wh[8];
        for (int b = 0; b < 4; b++) {
            wh[2 * b] = w_first + offset + b * HALF_REGION;
            wh[2 * b + 1] = w_second + offset + b * HALF_REGION;
        }
''' + s[i:]
    kernel.write_text(s, encoding="utf-8", newline="\n")


def prepare(dest):
    """Stage only pinned inputs. The compiler runs in a fresh Linux directory."""
    dest.mkdir(parents=True, exist_ok=False)
    pins = Path(__file__).with_name
    lines = pins("fastflow_short.sha256").read_text(encoding="ascii").splitlines()
    lines.extend(line for line in pins("fastflow.sha256").read_text(encoding="ascii").splitlines()
                 if "flm/src/include/nlohmann/" in line)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda line: fetch(dest, line), lines))
    kit = dest / "flm/flm-dev-kit"
    shutil.copytree(dest / "flm/src/include/nlohmann", kit / "FLM_DLL/include/nlohmann")
    specialize(kit / "FLM_Xclbin" / UNIT)
    # Build on Linux storage. The upstream switch generator creates symlinks.
    (dest / "compile.sh").write_text("""set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
cp -r "$here/flm/flm-dev-kit" "$tmp/kit"
bash "$tmp/kit/FLM_Xclbin/LiquidAI/d1_switches/build.sh" "$tmp/out"
mkdir "$here/kernel"
cp "$tmp/out/d1_switches_base.xclbin" "$here/kernel/short.xclbin"
cp "$tmp/out/d1.switches" "$here/kernel/short.switches"
""", encoding="ascii", newline="\n")


def build(output):
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "inputs"
        prepare(stage)
        subprocess.run(["docker", "run", "--rm", "--network=none", "--mount",
                        f"type=bind,source={stage},target=/workspace", IMAGE,
                        "bash", "/workspace/compile.sh"], check=True)
        verify_short(stage / "kernel")
        shutil.copytree(stage / "kernel", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the kernel and control packets")
    parser.add_argument("--prepare-only", action="store_true", help="Stage sources for an existing Linux toolchain")
    args = parser.parse_args()
    (prepare if args.prepare_only else build)(args.output.resolve())
