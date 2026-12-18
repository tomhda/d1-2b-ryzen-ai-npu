"""Compare the optional d1 operators with the original ONNX Runtime CPU kernels."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from d1npu2 import attention


class GraphTests(unittest.TestCase):
    def test_window_rows_follow_the_runtime(self):
        self.assertEqual(attention.window_tile_rows("1.27.0"), 128)
        self.assertEqual(attention.window_tile_rows("1.30.0"), 256)
        with self.assertRaisesRegex(RuntimeError, "Tiled attention"):
            attention.window_tile_rows("1.28.0")

    def test_unknown_graph_is_rejected_before_rewrite(self):
        with self.assertRaisesRegex(ValueError, "original d1-2B"):
            attention.rewrite(b"another export")

    def test_missing_dll_has_build_instructions(self):
        with patch.object(attention, "LIBRARY", Path("missing/d1_attention.dll")):
            with self.assertRaisesRegex(FileNotFoundError, "tools/build_attention.py"):
                attention.prepare(None, None)

    def test_profile_checks_provider_and_both_kinds_of_attention(self):
        from d1npu2.engine import D1
        import json
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock

        engine = D1.__new__(D1)
        engine.vision = None
        engine.tiled_attention = True
        engine.fused_swiglu = False
        engine.packed_projections = False
        engine._language_calls = 1
        with TemporaryDirectory() as root:
            engine.profile_dir = Path(root)
            path = engine.profile_dir / "language.json"
            engine.language = Mock()
            engine.language.end_profiling.return_value = str(path)
            cpu = "CPUExecutionProvider"
            npu = "RyzenAILightExecutionProvider"
            def record(placements):
                events = [{"args": {"provider": provider, "op_name": name}}
                          for provider, name, count in placements for _ in range(count)]
                path.write_text(json.dumps(events))
            layers = [(cpu, "PackedAttention", 6), (cpu, "WindowAttention", 5)]
            record([(npu, "MatMulNBitsBf", 143), *layers])
            self.assertEqual(engine.profiles()["language"]["npu_projection_events"]["actual"], 143)
            record([(cpu, "MatMulNBitsBf", 143), *layers])
            with self.assertRaisesRegex(RuntimeError, "NPU"):
                engine.profiles()
            for missing in layers:
                record([(npu, "MatMulNBitsBf", 143), *[item for item in layers if item != missing]])
                with self.assertRaisesRegex(RuntimeError, missing[1]):
                    engine.profiles()
            engine.fused_swiglu = True
            for provider, count in ((cpu, 0), (cpu, 23), (npu, 24)):
                record([(npu, "MatMulNBitsBf", 143), *layers, (provider, "SwiGLU", count)])
                with self.assertRaisesRegex(RuntimeError, "SwiGLU"):
                    engine.profiles()
            record([(npu, "MatMulNBitsBf", 143), *layers, (cpu, "SwiGLU", 24)])
            engine.profiles()
            engine.packed_projections = True
            packed = [(npu, "MatMulNBitsBf", 97), (cpu, "PackedSwiGLU", 24), (cpu, "UnpackKQV", 11)]
            record([*packed, *layers])
            self.assertEqual(engine.profiles()["language"]["npu_projection_events"]["expected"], 97)
            for missing in packed:
                record([*(item for item in packed if item != missing), *layers])
                with self.assertRaises(RuntimeError):
                    engine.profiles()

    @unittest.skipUnless(os.environ.get("D1_2B_MODEL"), "Set D1_2B_MODEL to the released model directory")
    def test_rewrite_keeps_external_weights_and_outputs(self):
        import onnx
        import onnxruntime as ort
        path = Path(os.environ["D1_2B_MODEL"]) / "language/model.onnx"
        data = path.read_bytes()
        before = onnx.load_model_from_string(data)
        model = attention.rewrite(data)
        ops = [n.op_type for n in model.graph.node]
        self.assertEqual(ops.count("PackedAttention"), 6)
        self.assertEqual(ops.count("WindowAttention"), 5)
        widths = [onnx.helper.get_attribute_value(a) for n in model.graph.node
                  if n.op_type == "WindowAttention" for a in n.attribute if a.name == "tile_size"]
        self.assertEqual(widths, [attention.window_tile_rows(ort.__version__)] * 5)
        self.assertEqual(ops.count("MatMulNBitsBf"), 143)
        self.assertEqual(ops.count("RotaryEmbedding"), 22)
        self.assertNotIn("MultiHeadAttention", ops)
        self.assertNotIn("GroupQueryAttention", ops)
        self.assertFalse(any("/set_mask/" in n.name for n in model.graph.node))
        self.assertEqual(list(model.graph.input), list(before.graph.input))
        self.assertEqual(list(model.graph.output), list(before.graph.output))
        for graph in (before.graph, model.graph):
            self.assertEqual(sum(bool(t.external_data) for t in graph.initializer), 271)
        self.assertEqual(
            {t.name: t for t in before.graph.initializer if t.external_data},
            {t.name: t for t in model.graph.initializer if t.external_data},
        )
        self.assertEqual(data, path.read_bytes())


def make_session(op, inputs, outputs, attributes):
    import onnxruntime as ort
    from onnx import helper as h
    domain = attention.DOMAIN if op in ("PackedAttention", "WindowAttention") else "com.microsoft"

    def values(spec):
        return [h.make_tensor_value_info(k, dtype, dims) for k, (dtype, dims) in spec.items() if k]

    names = list(inputs)
    if op == "MultiHeadAttention":
        names[3:3] = ["", ""]  # no projection bias or key padding mask
    node = h.make_node(op, names, list(outputs), domain=domain, **attributes)
    graph = h.make_graph([node], "cpu_test", values(inputs), values(outputs))
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 21), h.make_opsetid(domain, 1)],
                         ir_version=10)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if domain == attention.DOMAIN:
        so.register_custom_ops_library(str(attention.LIBRARY))
    return ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])


@unittest.skipUnless(os.name == "nt" and attention.LIBRARY.is_file() and importlib.util.find_spec("onnxruntime")
                     and importlib.util.find_spec("onnx"), "Run tools/build_attention.py in the Ryzen AI SDK")
class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import onnxruntime as ort
        from onnx import TensorProto as T
        q = T.FLOAT, [1, "s", 2048]
        kv = T.FLOAT, [1, "s", 512]
        cache = T.FLOAT, [1, 4, "s", 128]
        past = T.FLOAT, [1, 4, 0, 128]
        mask = T.INT64, [1, "s"]
        inputs = {"q": q, "k": kv, "v": kv}
        outputs = {"y": q, "pk": cache, "pv": cache}
        cls.packed = make_session(
            "PackedAttention", {**inputs, "ids": mask, "valid": mask}, {"y": q},
            dict(tile_size=attention.TILE_ROWS))
        cls.window = make_session("WindowAttention", {**inputs, "valid": mask}, outputs,
                                  dict(tile_size=attention.window_tile_rows(ort.__version__)))
        cls.mha = make_session(
            "MultiHeadAttention", {"q": q, "k": q, "v": q,
                                    "bias": (T.FLOAT, [1, 1, "s", "s"])},
            {"y": q}, dict(num_heads=16, scale=0.0883883461356163, unidirectional=0))
        cls.gqa = make_session(
            "GroupQueryAttention", {**inputs, "past_k": past, "past_v": past, "last": (T.INT32, [1]),
                                    "total": (T.INT32, [])}, outputs,
            dict(num_heads=16, kv_num_heads=4, local_window_size=256, scale=0.0883883461356163,
                 do_rotary=0, softcap=0.0, rotary_interleaved=0, smooth_softmax=-1,
                 qk_output=0, k_quant_type="NONE", v_quant_type="NONE"))

    @staticmethod
    def feeds(s):
        import numpy as np
        rng = np.random.default_rng(1600 + s)
        return {key: rng.standard_normal((1, s, width), dtype=np.float32)
                for key, width in (("q", 2048), ("k", 512), ("v", 512))}

    def check_packed(self, lengths):
        import numpy as np
        ids = np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)
        ids[ids == 0] = -1
        s = len(ids)
        feeds = self.feeds(s)
        allowed = (ids[:, None] == -1) | (ids[None, :] == -1) | (ids[:, None] == ids[None, :])
        bias = np.where(allowed, np.float32(0), np.finfo(np.float32).min)[None, None]

        def expand(x):
            return x.reshape(1, s, 4, 128).repeat(4, axis=2).reshape(1, s, 2048)

        expected = self.mha.run(None, dict(q=feeds["q"], k=expand(feeds["k"]),
                                           v=expand(feeds["v"]), bias=bias))[0]
        actual = self.packed.run(None, dict(feeds, ids=ids[None], valid=np.ones((1, s), np.int64)))[0]
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def check_window(self, s):
        import numpy as np
        feeds = self.feeds(s)
        empty = np.empty((1, 4, 0, 128), np.float32)
        expected = self.gqa.run(None, dict(feeds, past_k=empty, past_v=empty,
                                           last=np.array([s - 1], np.int32), total=np.array(s, np.int32)))
        actual = self.window.run(None, dict(feeds, valid=np.ones((1, s), np.int64)))
        for result, reference in zip(actual, expected):
            np.testing.assert_array_equal(result.view(np.uint32), reference.view(np.uint32))

    def test_mask_order_and_alignment(self):
        for lengths in ([21, 9], [1, 1, 1], [1, 5, 700, 34], [31, 83, 72, 300, 91], [128, 128, 128, 129],
                        [273, 25, 59, 28, 30, 26, 54, 40, 29, 30, 33, 28, 30],
                        [273, 81, 92, 71, 34, 57, 107, 77, 29, 60, 71, 30, 91]):
            with self.subTest(lengths=lengths):
                self.check_packed(lengths)

    def test_window_and_exported_caches(self):
        for s in (30, 127, 128, 129, 255, 256, 257, 384, 385, 512, 513, 685, 769, 1025, 1073):
            with self.subTest(length=s):
                self.check_window(s)

    @unittest.skipUnless(os.environ.get("D1_2B_TEST_MAX"), "Full-length CPU reference needs extra RAM")
    def test_context_limit(self):
        self.check_packed([1024] + [256] * 12)
        self.check_window(4096)

    def test_bad_mask_and_noncontiguous_question_groups_raise(self):
        import numpy as np
        feeds = self.feeds(4)
        valid = np.ones((1, 4), np.int64)
        for ids in ([-1, 1, 2, 1], [-1, 0, 1, 1], [-1, -1, -1, -1], [1, 1, 2, 2]):
            with self.assertRaisesRegex(Exception, "question|state"):
                self.packed.run(None, dict(feeds, ids=np.array([ids], np.int64), valid=valid))
        valid[0, -1] = 0
        for session, extra in ((self.packed, dict(ids=np.array([[-1, 1, 2, 2]], np.int64))),
                               (self.window, {})):
            with self.assertRaisesRegex(Exception, "unpadded"):
                session.run(None, dict(feeds, valid=valid, **extra))
