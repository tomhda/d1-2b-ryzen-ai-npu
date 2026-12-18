"""Optional Windows FastFlowLM backend for d1-2B with the existing question contract."""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
from pathlib import Path
import threading
import time
import weakref

import numpy as np
from PIL import Image

from .inputs import Inputs
from .questions import format_answer, validate_questions, validate_state


class _Set(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in ("length", "questions", "columns", "image_pos")] + [
        (k, ct.c_void_p) for k in ("ids", "edges", "slots", "codes", "logits")
    ]


def _load(path):
    dll = ct.CDLL(str(path))
    ptr, text, num = ct.c_void_p, ct.c_char_p, ct.c_int
    for name, result, args in (
        ("d1_create", ptr, [text, text]),
        ("d1_error", text, []),
        ("d1_destroy", None, [ptr]),
        ("d1_prepare_vision", num, [ptr, text]),
        ("d1_encode_image", num, [ptr, ptr, num]),
        ("d1_run", num, [ptr, ct.POINTER(_Set), num]),
    ):
        func = getattr(dll, name)
        func.restype = result
        func.argtypes = args
    return dll


def _patches(image):
    """Bicubic 640x384, 2x2 merge blocks, RGB channels then two identical frames."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            image = opened.convert("RGB")
    rgb = image.convert("RGB").resize((640, 384), Image.Resampling.BICUBIC)
    # Normalize only 256 possible intensities, rounding float32 to bfloat16 once.
    raw = ((np.arange(256, dtype=np.float32) - 127.5) / 127.5).view(np.uint32)
    lut = ((raw + 0x7fff + ((raw >> 16) & 1)) >> 16).astype(np.uint16)
    blocks = np.asarray(rgb).reshape(12, 2, 16, 20, 2, 16, 3).transpose(0, 3, 1, 4, 6, 2, 5)
    return np.repeat(lut[blocks][..., None, :, :], 2, axis=-3).reshape(960, 1536)


class _Prepared:
    def __init__(self, encoder, state, group, image, index):
        self.index = index
        self.group = group
        feed, self.typed = encoder.prepare(state, group, has_image=image)
        self.ids = feed["input_ids"][0].astype(np.int32)
        self.slots = feed["slot_positions"].astype(np.int32)
        prefix = np.count_nonzero(feed["question_ids"] == -1)
        self.edges = np.array([prefix, *(self.slots + 1)], dtype=np.int32)
        self.codes = np.array(sorted({
            token for q in self.typed for option in encoder.prompt.readout_ids(encoder.tokenizer, q)
            for token in option
        }), dtype=np.int32)
        self.logits = np.empty((len(group), len(self.codes)), dtype=np.float32)
        position = -1
        if image:
            loc = np.flatnonzero(self.ids == 125030)
            if len(loc) != 240 or loc[-1] - loc[0] != 239:
                raise ValueError("Expected a single contiguous image span")
            position = int(loc[0])
        # Keep the owning arrays alive until inference and readout both finish.
        self.native = _Set(len(self.ids), len(group), len(self.codes), position,
                           self.ids.ctypes.data, self.edges.ctypes.data, self.slots.ctypes.data,
                           self.codes.ctypes.data, self.logits.ctypes.data)

    def answers(self, encoder):
        if not np.isfinite(self.logits).all():
            raise ValueError("Nonfinite decision logits")
        for (name, q), typed, row in zip(self.group.items(), self.typed, self.logits):
            # Subtracting the common log normalizer cancels in the option softmax.
            scores = dict(zip(self.codes.tolist(), row.tolist()))
            values = encoder.prompt.readout(encoder.tokenizer, typed, scores, encoder.calibration)
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite decision probabilities")
            labels = ["yes", "no"]
            if q["type"] == "choice":
                labels = list(q["criteria"])
            elif q["type"] == "score":
                labels = [str(i) for i in range(len(q["criteria"]))]
            yield name, format_answer(q["type"], labels, values, q.get("threshold", .5),
                                      q.get("invert", False), q["criteria"] if q["type"] == "score" else None)


def _batches(sets):
    batch, rows = [], 0
    for item in sets:
        padded = (len(item.ids) + 255) // 256 * 256
        if padded > 4096:
            raise ValueError("Input exceeds 4096 tokens")
        if rows + padded > 4096:
            yield batch
            batch, rows = [], 0
        batch.append(item)
        rows += padded
    if batch:
        yield batch


class FastFlowD1:
    """One native session. Use as a context manager to release all device resources."""

    def __init__(self, model_dir, fastflow_dir):
        root = Path(fastflow_dir).resolve()
        package = root / "D1-2B-NPU2"
        native = root / "native"
        if any(os.environ.get(k) is not None for k in ("D1_XCLBIN_DIR", "D1_SWITCH_DIR")):
            raise ValueError("Unset D1_XCLBIN_DIR and D1_SWITCH_DIR to use the matching native kernels")
        if not str(root).isascii():
            raise ValueError("The Windows FastFlowLM engine requires an ASCII runtime path")
        config = hashlib.sha256((package / "config.json").read_bytes()).hexdigest()
        if (config != "06d1ed34cfe84553fd856595bae2475b89b367380a4c75d92daf597c69d3cbd3"
                or (package / "model.q4nx").stat().st_size != 2197862720):
            raise ValueError("Expected the pinned FastFlowLM/D1-2B-NPU2 package")
        self.encoder = Inputs(model_dir)
        self._vision_path = package / "vision_weight.q4nx"
        self._dll = _load(native / "bin/d1_fastflow.dll")
        self._lock = threading.RLock()
        self._ctx = self._dll.d1_create(bytes(package), bytes(native))
        self._check(not self._ctx)
        self._release = weakref.finalize(self, self._dll.d1_destroy, self._ctx)
        self._vision_ready = False
        self.last_timing = {}

    def _check(self, failed):
        if failed:
            raise RuntimeError(self._dll.d1_error().decode(errors="replace"))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            self._release()

    def _ensure_open(self):
        if not self._release.alive:
            raise RuntimeError("FastFlowD1 session is closed")

    def prepare_vision(self):
        with self._lock:
            self._ensure_open()
            if not self._vision_ready:
                if self._vision_path.stat().st_size != 216121696:
                    raise ValueError("Unexpected FastFlowLM vision weights")
                self._check(self._dll.d1_prepare_vision(self._ctx, bytes(self._vision_path)))
                self._vision_ready = True

    def decide(self, state, questions, image=None):
        return self._decide([validate_state(state)], questions, image)[0]

    def decide_text_batch(self, states, questions):
        """Apply the same questions to independent text requests in input order."""
        if not isinstance(states, (list, tuple)) or not states:
            raise ValueError("states must be a nonempty list or tuple of text states")
        return self._decide([validate_state(state) for state in states], questions, None)

    def _decide(self, states, questions, image):
        items = list(validate_questions(questions).items())
        with self._lock:
            self._ensure_open()
            started = time.perf_counter()
            sets = (
                _Prepared(self.encoder, state, dict(items[i:i+12]), image is not None, index)
                for index, state in enumerate(states) for i in range(0, len(items), 12)
            )
            vision_s = 0.
            if image is not None:
                self.prepare_vision()
                data = _patches(image)
                t = time.perf_counter()
                self._check(self._dll.d1_encode_image(self._ctx, data.ctypes.data, data.size))
                vision_s = time.perf_counter() - t
            tokens, times, result = [], [], [{} for _ in states]
            for batch in _batches(sets):
                descriptors = (_Set * len(batch))(*(item.native for item in batch))
                t = time.perf_counter()
                self._check(self._dll.d1_run(self._ctx, descriptors, len(batch)))
                times.append(time.perf_counter() - t)
                for item in batch:
                    tokens.append(len(item.ids))
                    result[item.index].update(item.answers(self.encoder))
            self.last_timing = dict(total_s=time.perf_counter() - started, vision_s=vision_s,
                                    packed_tokens=tokens, language_s=times)
            return result
