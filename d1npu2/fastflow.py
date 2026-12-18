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
from .packing import question_groups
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
    if hasattr(dll, "d1_encode_image_grid"):
        dll.d1_encode_image_grid.restype = num
        dll.d1_encode_image_grid.argtypes = [ptr, ptr, num, num, num]
    if hasattr(dll, "d1_pack_rgb"):
        dll.d1_pack_rgb.restype = num
        dll.d1_pack_rgb.argtypes = [text, num, num, num, ptr, ptr, num]
    return dll


DEFAULT_SIZE = (640, 384)


def _validate_size(size):
    if (not isinstance(size, (tuple, list)) or len(size) != 2
            or not all(type(v) is int and v > 0 and v % 32 == 0 for v in size)
            or not 65536 <= size[0] * size[1] <= 1638400):
        raise ValueError("Width and height must be positive multiples of 32 with 65536 to 1638400 pixels")
    return tuple(size)


def _resize(image, size):
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            image = opened.convert("RGB")
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image if image.size == size else image.resize(size, Image.Resampling.BICUBIC)


def _pixel_table():
    raw = ((np.arange(256, dtype=np.float32) - 127.5) / 127.5).view(np.uint32)
    return ((raw + 0x7fff + ((raw >> 16) & 1)) >> 16).astype(np.uint16)


_PIXEL_BF16 = _pixel_table()


def _patches(rgb, *, pixels=None, pack=None):
    """2x2 merge blocks, RGB channels then two identical frames."""
    w, h = rgb.size
    if pixels is None:
        pixels = rgb.tobytes()
    if pack is not None:
        result = np.empty((w * h // 256, 1536), dtype=np.uint16)
        if pack(pixels, len(pixels), w, h, _PIXEL_BF16.ctypes.data, result.ctypes.data, result.size):
            raise ValueError("Invalid RGB patch layout")
        return result
    blocks = np.frombuffer(pixels, np.uint8).reshape(h//32, 2, 16, w//32, 2, 16, 3).transpose(0, 3, 1, 4, 6, 2, 5)
    return np.repeat(_PIXEL_BF16[blocks][..., None, :, :], 2, axis=-3).reshape(-1, 1536)


class _Prepared:
    def __init__(self, encoder, state, group, image_tokens, index):
        self.index = index
        self.group = group
        feed, self.typed = encoder.prepare(state, group, has_image=bool(image_tokens), image_tokens=image_tokens)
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
        if image_tokens:
            loc = np.flatnonzero(self.ids == 125030)
            if len(loc) != image_tokens or loc[-1] - loc[0] != image_tokens - 1:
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

    def __init__(self, model_dir, fastflow_dir, *, cache_image=True, pack_questions=False):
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
        self._grid = getattr(self._dll, "d1_encode_image_grid", None)
        self._pack_rgb = getattr(self._dll, "d1_pack_rgb", None)
        if pack_questions and self._grid is None:
            raise RuntimeError("Rebuild the FastFlowLM bridge with tools/build_fastflow.py for adaptive grouping")
        self._cache_image = cache_image
        self._image_key = None
        self._pack_questions = pack_questions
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
            self._image_key = None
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

    def _encode_image(self, image, size):
        if self._grid is None and size != DEFAULT_SIZE:
            raise RuntimeError("Rebuild the FastFlowLM bridge with tools/build_fastflow.py for variable image sizes")
        rgb = _resize(image, size)
        # A path or a PIL object can change in place. Retain only the digest and
        # dimensions of the exact RGB input to the single native vision slot.
        pixels = rgb.tobytes()
        key = (size, hashlib.sha256(pixels).digest()) if self._cache_image else None
        if key is not None and key == self._image_key:
            return 0., True
        self.prepare_vision()
        data = _patches(rgb, pixels=pixels, pack=self._pack_rgb)
        self._image_key = None  # A failed encode must never associate old pixels with new features.
        t = time.perf_counter()
        if self._grid is None:
            code = self._dll.d1_encode_image(self._ctx, data.ctypes.data, data.size)
        else:
            w, h = size
            code = self._grid(self._ctx, data.ctypes.data, data.size, h // 16, w // 16)
        self._check(code)
        self._image_key = key
        return time.perf_counter() - t, False

    def decide(self, state, questions, image=None, *, image_size=None):
        if image is None and image_size is not None:
            raise ValueError("image_size requires an image")
        size = DEFAULT_SIZE if image_size is None else _validate_size(image_size)
        return self._decide([validate_state(state)], questions, image, size)[0]

    def decide_text_batch(self, states, questions):
        """Apply the same questions to independent text requests in input order."""
        if not isinstance(states, (list, tuple)) or not states:
            raise ValueError("states must be a nonempty list or tuple of text states")
        return self._decide([validate_state(state) for state in states], questions, None)

    def _decide(self, states, questions, image, size=None):
        items = list(validate_questions(questions).items())
        with self._lock:
            self._ensure_open()
            started = time.perf_counter()
            image_tokens = size[0] * size[1] // 1024 if image is not None else 0
            sets = (
                _Prepared(self.encoder, state, group, image_tokens, index)
                for index, state in enumerate(states)
                for group in question_groups(self.encoder, state, items, image_tokens, self._pack_questions)
            )
            vision_s, hit = 0., False
            if image is not None:
                vision_s, hit = self._encode_image(image, size)
            tokens, times, result = [], [], [{} for _ in states]
            groups = []
            for batch in _batches(sets):
                descriptors = (_Set * len(batch))(*(item.native for item in batch))
                t = time.perf_counter()
                self._check(self._dll.d1_run(self._ctx, descriptors, len(batch)))
                times.append(time.perf_counter() - t)
                for item in batch:
                    groups.append(len(item.group))
                    tokens.append(len(item.ids))
                    result[item.index].update(item.answers(self.encoder))
            self.last_timing = dict(total_s=time.perf_counter() - started, vision_s=vision_s,
                                    packed_tokens=tokens, language_s=times, question_counts=groups,
                                    vision_cached=hit, image_size=size if image is not None else None)
            return result
