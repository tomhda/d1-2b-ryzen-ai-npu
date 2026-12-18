"""Fuse only the BF16-to-BF16 portion of each MLP in the pinned d1 graph."""


def activation_table():
    """Evaluate every possible BF16 gate once with the installed CPU kernel."""
    import numpy as np
    import onnxruntime as ort
    from onnx import helper as h, TensorProto

    def vector(name):
        return h.make_tensor_value_info(name, TensorProto.FLOAT, [65536])

    graph = h.make_graph([h.make_node("QuickGelu", ["x"], ["y"], domain="com.microsoft", alpha=1.0)],
                         "silu", [vector("x")], [vector("y")])
    model = h.make_model(graph, ir_version=10, opset_imports=[
        h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)])
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    values = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)
    return session.run(None, {"x": values})[0]


def fuse(graph, domain):
    from onnx import helper, numpy_helper

    table = "d1npu2_silu_table"
    graph.initializer.append(numpy_helper.from_array(activation_table(), table))
    by_output = {out: node for node in graph.node for out in node.output if out}
    count = 0
    for node in graph.node:
        if node.op_type != "CastAvx" or "/mlp/Mul/output_0_" not in node.name:
            continue
        mul = by_output[node.input[0]]
        act, up = (by_output[x] for x in mul.input)
        gate = by_output[act.input[0]]
        if (mul.op_type, act.op_type, gate.op_type, up.op_type) != ("Mul", "Mul", "CastAvx", "CastAvx"):
            raise ValueError("Unexpected d1-2B SwiGLU inputs")
        node.CopyFrom(helper.make_node("SwiGLU", [gate.input[0], up.input[0], table],
                                      list(node.output), domain=domain, name=mul.name + "/fused"))
        count += 1
    if count != 24:
        raise ValueError("Expected 24 d1-2B SwiGLU layers")
