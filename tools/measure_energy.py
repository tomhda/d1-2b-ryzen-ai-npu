"""Measure the three-question screen preset on Windows without changing the NPU power mode."""
import argparse
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter, sleep
import traceback

from PIL import Image

import d1npu2
from d1npu2.cli import native_output_to_stderr


class CounterValue(ctypes.Structure):
    _fields_ = [("status", wintypes.DWORD), ("value", ctypes.c_double)]


def check(rc):
    if rc:
        raise OSError(f"Windows Energy Meter unavailable (PDH 0x{rc & 0xffffffff:08x})")


class PowerMeter:
    """Compute average watts from the PDH rate over two collection times."""

    def __init__(self):
        self.pdh = ctypes.WinDLL("pdh.dll")
        self.query = wintypes.HANDLE()
        self.counters = {}

    def __enter__(self):
        check(self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.query)))
        try:
            for name in ("System", "APU", "CPU", "GPU", "NPU"):
                counter = wintypes.HANDLE()
                path = rf"\Energy Meter({name} Power)\Power"
                check(self.pdh.PdhAddEnglishCounterW(self.query, path, None, ctypes.byref(counter)))
                self.counters[name] = counter
        except BaseException:
            self.pdh.PdhCloseQuery(self.query)
            raise
        return self

    def __exit__(self, *_):
        self.pdh.PdhCloseQuery(self.query)

    def start(self):
        check(self.pdh.PdhCollectQueryData(self.query))
        self.begin = perf_counter()

    def finish(self, *, active=False):
        check(self.pdh.PdhCollectQueryData(self.query))
        seconds = perf_counter() - self.begin
        watts = {}
        for name, counter in self.counters.items():
            v = CounterValue()
            check(self.pdh.PdhGetFormattedCounterValue(counter, 0x200, None, ctypes.byref(v)))  # double
            if v.status not in (0, 1):
                raise ValueError(f"Invalid {name} counter status {v.status}")
            watts[name] = v.value / 1000  # mW
        validate_power(watts, active=active)
        return seconds, watts


def validate_power(watts, *, active):
    # PDH can return success and zero for frozen counters during Modern Standby.
    for name, value in watts.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {name} power reading: {value}")
    if watts["System"] == 0 or (active and watts["NPU"] == 0):
        raise RuntimeError("No energy recorded. Wake the PC and check the System and NPU counters.")


def power_mode():
    exe = Path(os.environ["SystemRoot"]) / "System32/AMD/xrt-smi.exe"
    output = subprocess.check_output([str(exe), "examine", "--report", "platform"],
                                     text=True, timeout=15, errors="replace")
    for line in output.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "Power Mode":
            return value.strip()
    raise RuntimeError("Cannot read the NPU power mode")


def measure(args):
    import onnxruntime as ort
    mode = power_mode()
    images = []
    for path in args.images:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    preset = Path(d1npu2.__file__).with_name("screen_check.json")
    questions = json.loads(preset.read_text(encoding="utf8"))
    engine = d1npu2.D1(args.model, tiled_attention=args.tiled_attention, fused_swiglu=args.fused_swiglu,
                       packed_projections=args.packed_projections)

    def decide(i):
        return engine.decide(args.state, questions, images[i % len(images)])

    for i in range(5):
        decide(i)
    count = args.repeats * len(images)
    reference = [None] * len(images)
    timings = []
    with PowerMeter() as meter:
        sleep(2)
        meter.start()
        sleep(6)
        idle_s, idle_w = meter.finish()
        for i in range(6):
            decide(i)
        meter.start()
        for i in range(count):
            start = perf_counter()
            answer = decide(i)
            timings.append(perf_counter() - start)
            j = i % len(images)
            if reference[j] is not None and answer != reference[j]:
                raise RuntimeError(f"Result changed for image {j + 1}")
            reference[j] = answer
        seconds, watts = meter.finish(active=True)
    if power_mode() != mode:
        raise RuntimeError("NPU power mode changed during the measurement")
    return dict(onnxruntime=ort.__version__, mode=mode, tiled_attention=args.tiled_attention,
                fused_swiglu=engine.fused_swiglu, packed_projections=engine.packed_projections,
                questions_per_screen=len(questions), screens=count,
                idle_s=idle_s, idle_w=idle_w, window_s=seconds, average_w=watts,
                median_ms=median(timings) * 1000,
                system_j_per_screen=watts["System"] * seconds / count,
                npu_j_per_screen=watts["NPU"] * seconds / count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--repeats", type=int, default=2, help="Number of passes over the image list")
    p.add_argument("--state", default="Inspect the provided browser screenshot.")
    p.add_argument("--tiled-attention", action="store_true")
    p.add_argument("--fused-swiglu", action="store_true")
    p.add_argument("--packed-projections", action="store_true")
    args = p.parse_args()
    if args.repeats < 2:
        p.error("At least two passes are needed to check repeatability")
    try:
        with native_output_to_stderr():
            result = measure(args)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    # Same provider shutdown workaround as the main CLI.
    os._exit(0)


if __name__ == "__main__":
    main()
