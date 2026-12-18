"""Packed projections must keep the original BF16 rounding and K/Q/V order."""
from collections import Counter
import importlib.util
import os
from pathlib import Path
import unittest

from d1npu2 import attention, swiglu


@unittest.skipUnless(os.name == "nt" and attention.LIBRARY.is_file() and importlib.util.find_spec("onnx")
                     and importlib.util.find_spec("onnxruntime"), "Build the d1 DLL in a Ryzen AI SDK")
class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import onnxruntime as ort
        from onnx import TensorProto as T, helper as h

        def matrix(name):
            return h.make_tensor_value_info(name, T.FLOAT, [1, "S", name + "_width"])

        nodes = [
            h.make_node("Cast", ["kqv"], ["kqv_bf"], to=T.BFLOAT16),
            h.make_node("UnpackKQV", ["kqv_bf"], ["k", "q", "v"], domain=attention.DOMAIN),
            h.make_node("Cast", ["pair"], ["pair_bf"], to=T.BFLOAT16),
            h.make_node("PackedSwiGLU", ["pair_bf", "table"], ["product"], domain=attention.DOMAIN),
            h.make_node("Cast", ["product"], ["out"], to=T.FLOAT),
        ]
        inputs = [matrix("pair"), matrix("kqv"), h.make_tensor_value_info("table", T.FLOAT, ["n"])]
        graph = h.make_graph(nodes, "packed", inputs, [matrix(n) for n in ("k", "q", "v", "out")])
        model = h.make_model(graph, ir_version=10, opset_imports=[
            h.make_opsetid("", 21), h.make_opsetid(attention.DOMAIN, 1)])
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.register_custom_ops_library(str(attention.LIBRARY))
        cls.session = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
        cls.table = swiglu.activation_table()

    def test_rows_and_tail_padding(self):
        import numpy as np
        rng = np.random.default_rng(771)
        for rows in (1, 7, 9, 129):
            pair = rng.standard_normal((1, rows, 16384), dtype=np.float32)
            kqv = rng.standard_normal((1, rows, 3072), dtype=np.float32)
            for value in (kqv, pair):
                value.view(np.uint32)[:] &= np.uint32(0xffff0000)
            # Ignore both padding regions, even if they contain NaNs.
            pair[:, :, 7680:8192] = np.nan
            pair[:, :, 15872:] = np.nan
            k, q, v, product = self.session.run(None, dict(kqv=kqv, pair=pair, table=self.table))
            np.testing.assert_array_equal(np.concatenate([k, q, v], axis=2), kqv)
            gate = pair[:, :, :7680].view(np.uint32) >> 16
            raw = (self.table[gate] * pair[:, :, 8192:15872]).view(np.uint32)
            rounded = (raw + 0x7fff + ((raw >> 16) & 1)) & np.uint32(0xffff0000)
            self.assertEqual(product.shape, (1, rows, 8192))
            np.testing.assert_array_equal(product[:, :, :7680].view(np.uint32), rounded)
            self.assertFalse(product[:, :, 7680:].view(np.uint32).any())

    def test_invalid_layout(self):
        import numpy as np
        for width, cols, table, op in ((16383, 3072, self.table, "PackedSwiGLU"),
                                       (16384, 3073, self.table, "UnpackKQV"),
                                       (16384, 3072, self.table[:-1], "PackedSwiGLU")):
            feeds = dict(kqv=np.zeros((1, 1, cols), np.float32),
                         pair=np.zeros((1, 1, width), np.float32), table=table)
            with self.assertRaisesRegex(Exception, op + " expects"):
                self.session.run(None, feeds)

    @unittest.skipUnless(os.getenv("D1_2B_MODEL"), "Set D1_2B_MODEL to the released model directory")
    def test_rewrite_and_external_ranges(self):
        import onnx
        import onnxruntime as ort
        from d1npu2 import projections
        path = Path(os.environ["D1_2B_MODEL"]) / "language/model.onnx"
        data = path.read_bytes()
        if ort.__version__.startswith("1.27."):
            with self.assertRaisesRegex(ValueError, "1.9.0"):
                attention.rewrite(data, packed_projections=True)
            return

        def ranges(graph):
            result = []
            for t in graph.initializer:
                if not t.name.endswith(".packed"):
                    continue
                d = {f.key: f.value for f in t.external_data}
                lo = int(d["offset"])
                hi = lo + int(d["length"])
                self.assertEqual(t.dims[0], hi - lo)
                result.append((lo, hi))
            merged = []
            for lo, hi in sorted(result):
                if merged and merged[-1][1] == lo:
                    lo = merged.pop()[0]
                if merged:
                    self.assertLess(merged[-1][1], lo)
                merged.append((lo, hi))
            return merged

        original = onnx.load_model_from_string(data).graph
        for tiled in (False, True):
            graph = attention.rewrite(data, tiled_attention=tiled, packed_projections=True).graph
            self.assertEqual(ranges(original), ranges(graph))
            self.assertEqual(list(original.input), list(graph.input))
            self.assertEqual(list(original.output), list(graph.output))
            counts = Counter(n.op_type for n in graph.node)
            self.assertEqual((counts["MatMulNBitsBf"], counts["CastAvx"]), (97, 135))
            self.assertEqual((counts["PackedSwiGLU"], counts["UnpackKQV"]), (24, 11))
            self.assertEqual(counts["PackedAttention"], 6 if tiled else 0)
            self.assertFalse(counts["SwiGLU"])
        modified = attention.rewrite(data, fused_swiglu=True).graph
        up = next(t for t in modified.initializer if ".mlp.up_proj." in t.name and t.name.endswith(".packed"))
        next(field for field in up.external_data if field.key == "offset").value = "0"
        with self.assertRaisesRegex(ValueError, "consecutive"):
            projections.pack(modified, attention.DOMAIN)
        self.assertEqual(path.read_bytes(), data)
