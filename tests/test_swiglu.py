"""Bit comparisons for the BF16 bridge. The CPU test does not require a model or an NPU."""
import importlib.util
import os
from pathlib import Path
import unittest

from d1npu2 import attention, swiglu


@unittest.skipUnless(os.name == "nt" and attention.LIBRARY.is_file() and importlib.util.find_spec("onnxruntime")
                     and importlib.util.find_spec("onnx"), "Use a supported Ryzen AI SDK and build the DLL")
class SwiGLUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import onnxruntime as ort
        from onnx import TensorProto as T, helper as h

        def matrix(name):
            return h.make_tensor_value_info(name, T.FLOAT, [1, "rows", "width"])

        nodes = [h.make_node("Cast", [arg], [arg + "_bf"], to=T.BFLOAT16) for arg in ("gate", "up")]
        nodes.extend([
            h.make_node("SwiGLU", ["gate_bf", "up_bf", "lut"], ["product"], domain=attention.DOMAIN),
            h.make_node("Cast", ["product"], ["actual"], to=T.FLOAT),
            h.make_node("QuickGelu", ["gate"], ["activated"], alpha=1.0, domain="com.microsoft"),
            h.make_node("Mul", ["activated", "up"], ["fp32"]),
            h.make_node("Cast", ["fp32"], ["reference_bf"], to=T.BFLOAT16),
            h.make_node("Cast", ["reference_bf"], ["reference"], to=T.FLOAT),
        ])
        inputs = [matrix("gate"), matrix("up"), h.make_tensor_value_info("lut", T.FLOAT, ["n"])]
        graph = h.make_graph(nodes, "compare", inputs, [matrix("actual"), matrix("reference")])
        model = h.make_model(graph, ir_version=10, opset_imports=[
            h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1), h.make_opsetid(attention.DOMAIN, 1)])
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.register_custom_ops_library(str(attention.LIBRARY))
        cls.session = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
        cls.table = swiglu.activation_table()

    def test_fp32_product_and_bfloat16_rounding(self):
        import numpy as np
        rng = np.random.default_rng(1234)
        for rows in (1, 5, 374):
            # Supply exactly representable operands so only the fused section differs.
            bits = rng.normal(size=(2, 1, rows, 7680)).astype(np.float32).view(np.uint32)
            bits &= np.uint32(0xffff0000)
            gate, up = bits.view(np.float32)
            # Exercise positive/negative zeros and products exactly halfway between BF16 values.
            gate.flat[:4] = [0., -0., 32., 48.]
            up.flat[:4] = [-1., 1., 0., 1.0078125]
            actual, expected = self.session.run(None, dict(gate=gate, up=up, lut=self.table))
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_reject_wrong_dimensions(self):
        import numpy as np
        for rows, width, entries in ((1, 7681, 65536), (1, 7680, 65535), (0, 7680, 65536)):
            x = np.zeros((1, rows, width), np.float32)
            with self.assertRaisesRegex(Exception, "SwiGLU expects"):
                self.session.run(None, dict(gate=x, up=x, lut=self.table[:entries]))

    @unittest.skipUnless(os.getenv("D1_2B_MODEL"), "Set D1_2B_MODEL to the released model directory")
    def test_projection_edges_and_external_weights(self):
        import onnx
        from collections import Counter
        path = Path(os.environ["D1_2B_MODEL"]) / "language/model.onnx"
        data = path.read_bytes()
        before = onnx.load_model_from_string(data).graph
        for tiled in (False, True):
            graph = attention.rewrite(data, tiled_attention=tiled, fused_swiglu=True).graph
            counts = Counter(n.op_type for n in graph.node)
            self.assertEqual((counts["SwiGLU"], counts["CastAvx"], counts["MatMulNBitsBf"]), (24, 168, 143))
            self.assertEqual(counts["PackedAttention"], 6 if tiled else 0)
            self.assertEqual(counts["WindowAttention"], 5 if tiled else 0)
            self.assertEqual(list(before.input), list(graph.input))
            self.assertEqual(list(before.output), list(graph.output))
            self.assertEqual([t for t in before.initializer if t.external_data],
                             [t for t in graph.initializer if t.external_data])
            self.assertEqual([n for n in before.node if n.op_type == "MatMulNBitsBf"],
                             [n for n in graph.node if n.op_type == "MatMulNBitsBf"])
        self.assertEqual(path.read_bytes(), data)
