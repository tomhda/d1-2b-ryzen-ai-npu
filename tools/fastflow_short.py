"""Specialize the pinned FastFlowLM host for the optional 128- and 256-row d1 kernels."""


def short_header(text, rows=128):
    if rows not in (128, 256):
        raise ValueError("Expected 128 or 256 rows")
    core = rows // 4
    groups = core // 8
    # At 256 rows, put logical groups 0,1,2,3 on physical rows 0,2,1,3.
    # This preserves the original 128-token alternation of the two K halves.
    # Only remap external X/Y. GLU writes directly into DOWN's input layout.
    namespace = "d1_small" if rows == 128 else "d1_mid"
    x = "i" if rows == 128 else "(i / 2 + 2 * (i % 2))"
    y = "(c % 4)" if rows == 128 else "(c % 4 / 2 + 2 * (c % 2))"
    for old, new, expected in (
        ("namespace d1_acc16", f"namespace {namespace}", 2),
        ("ROUND_M = 512", f"ROUND_M = {rows}", 1),
        ("HID_REGION_BYTES = 128", f"HID_REGION_BYTES = {core}", 1),
        ("rows / 128 * (channels", f"rows / {core} * (channels", 1),
        ("128 * (c % 4)", f"{core} * {y}", 1),
        ("{1, 128, 4, 64}", f"{{1, {core}, 4, 64}}", 1),
        ("{1, 1, 128, 512}", f"{{1, 1, {core}, 512}}", 1),
        ("8192, 1}", f"{core * 64}, 1}}", 2),
        ("{slices, 16, 4,", f"{{slices, {groups}, 4,", 1),
        ("64 * rm + 16 * i", f"{rows // 8} * rm + {groups} * {x}", 1),
        ("1, slices, 16, 32 * TILE", f"1, slices, {groups}, 32 * TILE", 1),
    ):
        if text.count(old) != expected:
            raise ValueError(f"Unexpected d1 matrix layout near {old!r}")
        text = text.replace(old, new)
    return text


def short_host(source, *, medium=False):
    def change(before, after):
        nonlocal source
        if source.count(before) != 1:
            raise ValueError(f"Unexpected d1 host near {before!r}")
        source = source.replace(before, after)

    change('#include "d1_acc16.hpp"', '#include "d1_acc16.hpp"\n#include "d1_small.hpp"')
    if medium:
        change('#include "d1_small.hpp"', '#include "d1_small.hpp"\n#include "d1_mid.hpp"')
    # Apps belong to their XRT context. All paths can use the same buffers,
    # including the prepacked weights. Only exchange contexts between passes.
    context = """
    npu_app_manager *short_mgr = nullptr, *short_attn = nullptr;
    d1_launch short_ll{{"cold_mm", "mm_then_attn", "attn_then_mm"}, "D1"};
    decltype(mm_apps) short_mm_apps;
    decltype(swa_apps) short_swa_apps;
    decltype(set_apps) short_set_apps;
    bool short_pass = false;

    void swap_contexts() noexcept {
        std::swap(mm_mgr, short_mgr);
        std::swap(attn_mgr, short_attn);
        mm_apps.swap(short_mm_apps);
        swa_apps.swap(short_swa_apps);
        set_apps.swap(short_set_apps);
        short_pass = !short_pass;
    }"""
    if medium:
        context += context.replace("short_", "mid_").replace("swap_contexts", "swap_mid")
    change("    stage_timer T;", "    stage_timer T;" + context)
    change("        bo_maker = mm_mgr->create_app();", """        if (!ll.ready || D != 2048 || I != 7680)
            throw std::runtime_error("Short d1 kernel requires d1-2B with control-packet switching");
        short_mgr = short_attn = npu->register_xclbin(utils::path_join(d, "short.xclbin"));
        if (!short_ll.ensure(short_mgr, utils::path_join(d, "short.switches")))
            throw std::runtime_error("Cannot load short d1 switches");
        bo_maker = mm_mgr->create_app();""")
    if medium:
        change("        bo_maker = mm_mgr->create_app();", """        mid_mgr = mid_attn = npu->register_xclbin(utils::path_join(d, "mid.xclbin"));
        if (!mid_ll.ensure(mid_mgr, utils::path_join(d, "mid.switches")))
            throw std::runtime_error("Cannot load 256-row d1 switches");
        bo_maker = mm_mgr->create_app();""")
    choose = """        if (S.size() == 1 && S[0].n <= 128) {
            swap_contexts();
            try { pipeline(steps, P.size()); }
            catch (...) { swap_contexts(); throw; }
            swap_contexts();
        }"""
    if medium:
        choose += " else " + choose.lstrip().replace("S.size() == 1 && S[0].n <= 128", "use_mid").replace(
            "swap_contexts", "swap_mid")
    change("        pipeline(steps, P.size());", choose + " else pipeline(steps, P.size());")
    # Keep all five d1 projections, their order, activations and K dimensions.
    start = source.index("        switch (kind) {", source.index("    npu_app& mm_app"))
    end = source.index("            case V_PATCH:", start)
    projections = source[start:end].replace("d1_acc16::", "d1_small::")
    dispatch = """        if (short_pass) {
            rows = 128;
""" + projections + """            default: throw std::runtime_error("Unsupported short projection");
            }
            return a;
        }
"""
    if medium:
        dispatch += dispatch.replace("short_pass", "mid_pass").replace("d1_small::", "d1_mid::").replace(
            "            rows = 128;\n", "").replace("short projection", "medium projection")
    source = source[:start] + dispatch + source[start:]
    launch = "short_pass ? short_ll : " + ("mid_pass ? mid_ll : ll" if medium else "ll")
    change("            ll.window(mm_mgr, hops, \"attn_then_mm\");\n            hops[0].runs.clear();\n"
           "        };\n#endif\n        for (const seq_rows& s : S) {",
           f"            ({launch}).window(mm_mgr, hops, \"attn_then_mm\");\n"
           "            hops[0].runs.clear();\n        };\n#endif\n        for (const seq_rows& s : S) {")

    # QKV is still running on the NPU. Its gate depends only on the input H.
    # Four accumulators reuse each load while preserving each dot product's order.
    change("        runs.back().start();\n        return runs;", """        runs.back().start();
        if (short_pass && kind == MM_QKV) {
            #pragma omp parallel for num_threads(host_threads()) schedule(static)
            for (int r = 0; r < (int)pt.live; ++r) {
                qkv_gate(L, pt.r0 + r);
            }
        }
        return runs;""")
    change("    void pipeline(", """    void qkv_gate(layer& L, uint32_t r) {
        const auto* hr = &H[(size_t)r * D];
        for (uint32_t h = 0; h < NH; h += 4) {
            const auto* gate = &L.gate[(size_t)h * D];
            __m512 v0 = _mm512_setzero_ps(), v1 = v0, v2 = v0, v3 = v0;
            for (uint32_t d = 0; d < D; d += 16) {
                const auto a = ld_bf(hr + d);
                v0 = _mm512_fmadd_ps(a, _mm512_loadu_ps(gate + d), v0);
                v1 = _mm512_fmadd_ps(a, _mm512_loadu_ps(gate + D + d), v1);
                v2 = _mm512_fmadd_ps(a, _mm512_loadu_ps(gate + 2*D + d), v2);
                v3 = _mm512_fmadd_ps(a, _mm512_loadu_ps(gate + 3*D + d), v3);
            }
            auto* g = &G[(size_t)r * NH + h];
            g[0] = sigmoidf(_mm512_reduce_add_ps(v0));
            g[1] = sigmoidf(_mm512_reduce_add_ps(v1));
            g[2] = sigmoidf(_mm512_reduce_add_ps(v2));
            g[3] = sigmoidf(_mm512_reduce_add_ps(v3));
        }
    }

    void pipeline(""")
    gate = "            if (short_pass) continue;\n"
    if medium:
        gate += "            if (S.size() == 1 && S[0].n > 512) { qkv_gate(L, r); continue; }\n"
    change("            // the gate reads", gate + "            // the gate reads")
    # The qk host still clears all padding. Only real rows need to be read.
    i = source.index("    void qk_host(")
    j = source.index("    void pack_seqs(", i)
    qk = source[i:j]
    live = "pt.live" if medium else "(short_pass ? pt.live : pt.rows)"
    change(qk, qk.replace("(size_t)pt.rows * W * 2", f"(size_t){live} * W * 2"))
    if medium:
        _long_pass(change)
    return source


def _long_pass(change):
    # Three separate output regions allow odd part counts without the first
    # matmul of the next stage overwriting the last part still on the host.
    change("        const uint32_t Rp = (R + 511) / 512 * 512;\n        grow(Rp);",
           """        const bool use_mid = S.size() == 1 && R == 768;
        const uint32_t Rp = use_mid ? R : (R + 511) / 512 * 512;
        grow(Rp);""")
    change("        auto P = parts_of(Rp);", """        auto P = use_mid
            ? std::vector<part>{{0, 256, 0}, {256, 256, 256}, {512, 256, 512}}
            : parts_of(Rp);""")
    change("        std::vector<step> steps;\n        for (uint32_t l = 0; l < layers.size(); l++) {",
           """        // After the last attention, only the answer rows and the
        // six preceding convolution inputs can affect the requested outputs.
        const uint32_t unit = use_mid ? 256 : 512;
        const bool tail = S.size() == 1 && Rp > 512 && !seqs[0].rows.empty()
            && layers.size() >= 2 && layers.back().kind == lfm3_block_kind::conv
            && layers[layers.size() - 2].kind != lfm3_block_kind::conv
            && std::all_of(seqs[0].rows.begin(), seqs[0].rows.end(), [&](int r) {
                return r >= (int)(Rp - unit) + 6 && r < (int)S[0].n;
            });
        std::vector<part> last;
        if (tail) last.push_back({Rp - unit, unit, 0, end - (Rp - unit)});
        std::vector<step> steps;
        for (uint32_t l = 0; l < layers.size(); l++) {""")
    change("            if (conv) {\n                for (const part& pt : P)",
           """            const bool trim = tail && l + 2 >= layers.size();
            const auto& out_parts = trim ? last : P;
            size_t barrier_from = steps.size();
            if (conv) {
                for (const part& pt : out_parts)""")
    change("                steps.push_back(std::move(a));\n                for (const part& pt : P)",
           """                steps.push_back(std::move(a));
                barrier_from = steps.size();
                for (const part& pt : out_parts)""")
    for kind in ("MM_O", "MM_GLU"):
        loop = ("            for (const part& pt : P)\n"
                "                steps.push_back({[this, &L, pt]() { return mm_start(" + kind + ", L, pt); },")
        change(loop, loop.replace("pt : P", "pt : out_parts"))
    change('                                 "mm_ffn", "post_ffn"});',
           """                                 "mm_ffn", "post_ffn"});
            // A single remaining part cannot overlap its own producer.
            if (trim)
                for (size_t k = barrier_from; k < steps.size(); ++k) steps[k].barrier = true;""")
