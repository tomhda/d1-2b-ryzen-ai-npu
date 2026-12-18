"""Group independent projections in the pinned d1-2B language graph.

The released G32 INT4 matrices are already adjacent, in the order expected by
the wider NPU kernels. Only the external tensor descriptors change in memory.
"""

from collections import Counter


def _combine(weights, projections, widths, target, output):
    from onnx import TensorProto, helper

    matrices = [weights[n.input[5]] for n in projections]
    offset = None
    total = 0
    for node, tensor, width in zip(projections, matrices, widths, strict=True):
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        expected = dict(K=2048, real_K=2048, N=min(width, 7680), real_N=width, bits=4,
                        block_size=32, mladf_version=b"v2")
        if (node.domain != "com.ryzenai" or node.op_type != "MatMulNBitsBf"
                or node.input[0] != target.input[0] or any(attrs.get(k) != v for k, v in expected.items())):
            raise ValueError("Incompatible d1-2B projection layout")
        data = {field.key: field.value for field in tensor.external_data}
        # The pinned 2048-row G32 format uses 1320 packed bytes per column.
        size = width * 1320
        start = int(data["offset"])
        if (tensor.data_type != TensorProto.INT8 or list(tensor.dims) != [size]
                or data.get("location") != "model.onnx.data" or int(data["length"]) != size
                or (offset is not None and start != offset)):
            raise ValueError("Expected consecutive d1-2B packed weights")
        total += size
        offset = start + size
    matrices[0].dims[0] = total
    next(field for field in matrices[0].external_data if field.key == "length").value = str(total)
    target.input[5] = matrices[0].name
    for attr in target.attribute:
        if attr.name in ("N", "real_N"):
            attr.i = sum(widths)
    target.output[0] = output
    return helper.make_tensor_value_info(output, TensorProto.BFLOAT16, [1, "sequence_length", sum(widths)])


def pack(graph, domain):
    """Run after SwiGLU fusion and before dead-code removal."""
    from onnx import helper

    weights = {t.name: t for t in graph.initializer}
    producers = {out: n for n in graph.node for out in n.output if out}
    by_name = {n.name: n for n in graph.node}
    casts = {n.input[0]: n for n in graph.node if n.op_type == "CastAvx"}
    values = {v.name: v for v in graph.value_info}
    layers = Counter()
    redundant = set()
    # Retain the gate and Q provider names, as recorded in model.pb.bin.
    # Reuse the existing downstream edge names so unused branches are pruned.
    for node in graph.node:
        if node.op_type == "SwiGLU" and node.domain == domain:
            gate, up = (producers[x] for x in node.input[:2])
            pair = gate.output[0] + ".gate_up"
            graph.value_info.append(_combine(weights, (gate, up), (8192, 8192), gate, pair))
            result = node.output[0]
            node.CopyFrom(helper.make_node("PackedSwiGLU", [pair, node.input[2]], [result],
                                          domain=domain, name=node.name + "/packed"))
            values[result].type.tensor_type.shape.dim[-1].dim_value = 8192
            layers["gate_up"] += 1
        elif node.op_type == "MatMulNBitsBf" and "/mlp/down_proj/" in node.name:
            # Down was already physically 8192 wide. PackedSwiGLU supplies the
            # last 512 zeros itself, avoiding another pad/trim by the provider.
            attrs = {a.name: a for a in node.attribute}
            if (attrs["K"].i, attrs["real_K"].i) != (7680, 8192):
                raise ValueError("Unexpected d1-2B FFN width")
            attrs["K"].i = 8192
            layers["down"] += 1
        elif node.op_type == "MatMulNBitsBf" and "/attn/a.q_proj/" in node.name:
            # The checkpoint stores K, Q, V in this order. All three read
            # exactly the same activation, including window attention.
            k = by_name[node.name.replace("a.q_proj", "b.k_proj")]
            v = by_name[node.name.replace("a.q_proj", "c.v_proj")]
            projections = (k, node, v)
            decoders = [casts[m.output[0]] for m in projections]
            packed = node.output[0] + ".kqv"
            graph.value_info.append(_combine(weights, projections, (512, 2048, 512), node, packed))
            redundant.update([k.name, v.name, decoders[0].name, decoders[2].name])
            decoders[1].CopyFrom(helper.make_node(
                "UnpackKQV", [packed], [c.output[0] for c in decoders],
                domain=domain, name=node.name + "/unpack"))
            layers["kqv"] += 1
    kept = [n for n in graph.node if n.name not in redundant]
    del graph.node[:]
    graph.node.extend(kept)
    if layers != {"gate_up": 24, "down": 24, "kqv": 11}:
        raise ValueError("Incomplete d1-2B projection groups")
