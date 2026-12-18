"""Measure warm single requests on four synthetic d1 workloads. No power changes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median
from time import perf_counter

from PIL import Image, ImageDraw

from d1npu2.fastflow import FastFlowD1


def portal():
    image = Image.new("RGB", (800, 480), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 800, 70), fill="#244b74")
    draw.text((30, 25), "EXAMPLE PORTAL", fill="white")
    draw.text((280, 120), "Sign in", fill="black")
    for y, label in [(180, "Email"), (260, "Password")]:
        draw.text((220, y), label, fill="black")
        draw.rectangle((220, y + 20, 580, y + 60), outline="gray", width=2)
    draw.rectangle((220, 350, 580, 390), fill="#244b74")
    draw.text((370, 365), "Continue", fill="white")
    return image


def questions(**items):
    return {key: {"type": "noul", "instructions": text} for key, text in items.items()}


def cases():
    # Exactly match the packed lengths with the pinned tokenizer, including questions.
    state = "Please refund my duplicate payment." + (
        " I purchased a ticket and the same transaction appears twice on the card statement."
        " Please check the records for both charges."
    ) * 60
    text = questions(refund="Is a refund requested?", urgent="Is this urgent?",
                     duplicate="Was the payment duplicated?")
    for tokens, length in [(123, 308), (676, 3336), (1244, 6452)]:
        yield tokens, dict(state=state[:length], questions=text)
    yield 431, dict(
        state="Inspect the provided browser screenshot. The user wants to sign in here.",
        questions=questions(login="Is there a sign-in form?", error="Is an error message shown?",
                            password="Is there a password field?", email="Is an email address requested?"),
        image=portal(), image_size=(640, 512),
    )


def measure(model, repeats, *, short_only=False):
    jobs = dict([next(cases())]) if short_only else dict(cases())
    answers = {}
    timings = {n: [] for n in jobs}
    if not short_only:
        model.prepare_vision()
    for i in range(5 + repeats):
        order = list(jobs)
        random.Random(31 + i).shuffle(order)
        for n in order:
            start = perf_counter()
            result = model.decide(**jobs[n])
            ms = (perf_counter() - start) * 1000
            info = model.last_timing
            if (info["packed_tokens"] != [n] or info["vision_cached"]
                    or info["question_counts"] != [len(jobs[n]["questions"])]):
                raise RuntimeError(f"Unexpected workload for {n} tokens: {info}")
            if result != answers.setdefault(n, result):
                raise RuntimeError(f"Answers or probabilities changed for {n} tokens")
            if i >= 5:
                timings[n].append(ms)
    digest = hashlib.sha256(json.dumps(answers, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(warmups=5, repeats=repeats, answer_sha256=digest,
                median_ms={n: round(median(values), 2) for n, values in timings.items()},
                samples_ms=timings, prefill_threads=os.getenv("FLM_PREFILL_THREADS", "auto"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--fastflow", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--short-only", action="store_true", help="Time only the 123-token text request")
    parser.add_argument("--output", type=Path, help="Write raw samples to a new JSON file")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.output and args.output.exists():
        parser.error("--output must be a new file")
    with FastFlowD1(args.model, args.fastflow, cache_image=False) as engine:
        report = measure(engine, args.repeats, short_only=args.short_only)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "samples_ms"}, indent=2))
