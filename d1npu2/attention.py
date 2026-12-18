"""Optional CPU operators and NPU projection packing for the released d1-2B graph."""
from hashlib import sha256
from pathlib import Path

DOMAIN = "d1npu2.cpu"
LIBRARY = Path(__file__).resolve().parent / "bin/win_amd64/d1_attention.dll"
# The rewrite removes the model's mask construction and expanded K/V paths.
# Pin the small ONNX protobuf (not the external weights) so a different mask
# or a future export can never silently acquire these semantics.
GRAPH_SHA256 = "572a0b282effb8d78e225a613d91c0bea49b9cb1c7b2edcc8c41e8c0cc191426"
TILE_ROWS = 128


def window_tile_rows(version):
    # ORT 1.30 changes the FP32 reduction order when a local tile starts
    # halfway through a 256-row block. The receptive field stays at 256.
    if version.startswith("1.30."):
        return 256
    if version.startswith("1.27."):
        return 128
    raise RuntimeError("Tiled attention requires Ryzen AI 1.8.0 or 1.9.0")


def _tile_attention(graph, window_rows):
    from onnx import helper

    by_output = {out: node for node in graph.node for out in node.output if out}

    # Bypass only Reshape -> Expand -> Reshape. Keep both rotary embeddings.
    def shared(name):
        for op in ("Reshape", "Expand", "Reshape"):
            node = by_output[name]
            if node.op_type != op:
                raise ValueError("Unexpected d1-2B key/value expansion")
            name = node.input[0]
        return name

    full = windows = 0
    for node in graph.node:
        if node.op_type == "MultiHeadAttention":
            q, k, v = node.input[:3]
            node.CopyFrom(helper.make_node(
                "PackedAttention", [q, shared(k), shared(v), "question_ids", "attention_mask"],
                list(node.output), name=node.name + "/packed", domain=DOMAIN, tile_size=TILE_ROWS))
            full += 1
        elif node.op_type == "GroupQueryAttention":
            # The pinned prefill graph supplies empty past caches. The operator
            # checks that attention_mask is all ones and derives lengths from S.
            node.CopyFrom(helper.make_node(
                "WindowAttention", [*node.input[:3], "attention_mask"], list(node.output),
                name=node.name + "/window", domain=DOMAIN, tile_size=window_rows))
            windows += 1
    if (full, windows) != (6, 5):
        raise ValueError("Expected six set and five window attention layers")


def rewrite(data, *, tiled_attention=True, fused_swiglu=False, packed_projections=False):
    if sha256(data).hexdigest() != GRAPH_SHA256:
        raise ValueError("Optional CPU operators require the original d1-2B language graph")
    import onnx
    import onnxruntime as ort
    from onnx import helper

    model = onnx.load_model_from_string(data)
    graph = model.graph
    if packed_projections and not ort.__version__.startswith("1.30."):
        raise ValueError("Packed projections require Ryzen AI 1.9.0")
    if fused_swiglu or packed_projections:
        from .swiglu import fuse
        fuse(graph, DOMAIN)
    if packed_projections:
        from .projections import pack
        pack(graph, DOMAIN)

    if tiled_attention:
        _tile_attention(graph, window_tile_rows(ort.__version__))
    model.opset_import.append(helper.make_opsetid(DOMAIN, 1))

    # Only keep nodes that still feed graph outputs, including the five
    # pairs of exported present keys/values.
    live = {value.name for value in graph.output}
    retained = []
    for node in reversed(graph.node):
        if any(name in live for name in node.output):
            retained.append(node)
            live.update(name for name in node.input if name)
    del graph.node[:]
    graph.node.extend(reversed(retained))
    for items in (graph.initializer, graph.value_info):
        kept = [item for item in items if item.name in live]
        del items[:]
        items.extend(kept)
    if packed_projections and sum(n.op_type == "MatMulNBitsBf" for n in graph.node) != 97:
        raise ValueError("Expected 97 packed NPU projections")
    return model


def prepare(path, options, *, tiled_attention=True, fused_swiglu=False, packed_projections=False):
    if not LIBRARY.is_file():
        raise FileNotFoundError("Run tools/build_attention.py before enabling optional CPU operators")
    model = rewrite(path.read_bytes(), tiled_attention=tiled_attention, fused_swiglu=fused_swiglu,
                    packed_projections=packed_projections)
    options.add_session_config_entry("session.model_external_initializers_file_folder_path", str(path.parent))
    options.register_custom_ops_library(str(LIBRARY))
    return model.SerializeToString()
