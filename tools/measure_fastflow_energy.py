"""Measure sustained FastFlowLM energy for the short text and image benchmarks on Windows."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

from d1npu2.fastflow import FastFlowD1
from examples.benchmark_fastflow import cases
from tools.measure_energy import PowerMeter, power_mode


def check_ac():
    status = (ctypes.c_ubyte * 12)()  # SYSTEM_POWER_STATUS
    if not ctypes.windll.kernel32.GetSystemPowerStatus(status) or status[0] != 1:
        raise RuntimeError("This benchmark requires AC power")


def prepare(model, *, short_only=False):
    jobs = dict([next(cases())]) if short_only else dict(cases())
    if not short_only:
        model.prepare_vision()
    answers = {n: model.decide(**job) for n, job in jobs.items()}
    data = json.dumps(answers, sort_keys=True, allow_nan=False).encode()
    return jobs, answers, hashlib.sha256(data).hexdigest()


def run_case(model, meter, tokens, job, reference, count):
    def decide():
        start = perf_counter()
        answer = model.decide(**job)
        ms = (perf_counter() - start) * 1000
        info = model.last_timing
        if (info["packed_tokens"] != [tokens] or info["vision_cached"]
                or info["question_counts"] != [len(job["questions"])]):
            raise RuntimeError(f"Unexpected workload for {tokens} tokens: {info}")
        if answer != reference:
            raise RuntimeError(f"Answers or probabilities changed for {tokens} tokens")
        return ms

    # Feed the meter the same workload for several updates before each window.
    warmups = 48 if tokens == 123 else 12
    for _ in range(warmups):
        decide()
    meter.start()
    samples = [decide() for _ in range(count)]
    seconds, watts = meter.finish(active=True)
    return dict(tokens=tokens, questions=len(job["questions"]), warmups=warmups, requests=count,
                window_s=seconds, average_w=watts, median_ms=median(samples),
                joules_per_request={k: w * seconds / count for k, w in watts.items()},
                samples_ms=samples)


def measure(model, prepared, *, text=256, image=64, reverse=False):
    jobs, answers, digest = prepared
    check_ac()
    mode = power_mode()
    order = [(123, text)]
    if 431 in jobs:
        order.append((431, image))
    if reverse:
        order.reverse()
    results = []
    with PowerMeter() as meter:
        sleep(2)
        meter.start()
        sleep(6)
        idle_s, idle_w = meter.finish()
        for tokens, count in order:
            check_ac()
            results.append(run_case(model, meter, tokens, jobs[tokens], answers[tokens], count))
            check_ac()
            if power_mode() != mode:
                raise RuntimeError("NPU power mode changed during the measurement")
    return dict(mode=mode, prefill_threads=os.getenv("FLM_PREFILL_THREADS", "auto"),
                answer_sha256=digest, idle_s=idle_s, idle_w=idle_w, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--fastflow", required=True, type=Path)
    order = parser.add_mutually_exclusive_group()
    order.add_argument("--short-only", action="store_true", help="Only measure 123-token text")
    order.add_argument("--reverse", action="store_true", help="Measure the image first")
    parser.add_argument("--output", type=Path, help="Save all samples to a new JSON file")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("--output must be a new file")
    check_ac()
    with FastFlowD1(args.model, args.fastflow, cache_image=False) as engine:
        prepared = prepare(engine, short_only=args.short_only)
        report = measure(engine, prepared, reverse=args.reverse)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    for case in report["results"]:
        del case["samples_ms"]
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
