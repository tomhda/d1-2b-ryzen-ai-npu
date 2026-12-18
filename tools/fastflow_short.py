"""Specialize the pinned FastFlowLM host for the optional 128-row d1 kernel."""


def short_header(text):
    # Each of four core rows handles 32 tokens. Quarter both the row count
    # and the intermediate GLU layout. Leave all weight and K strides intact.
    for old, new, expected in (
        ("namespace d1_acc16", "namespace d1_small", 2),
        ("ROUND_M = 512", "ROUND_M = 128", 1),
        ("HID_REGION_BYTES = 128", "HID_REGION_BYTES = 32", 1),
        ("rows / 128 * (channels", "rows / 32 * (channels", 1),
        ("128 * (c % 4)", "32 * (c % 4)", 1),
        ("{1, 128, 4, 64}", "{1, 32, 4, 64}", 1),
        ("{1, 1, 128, 512}", "{1, 1, 32, 512}", 1),
        ("8192, 1}", "2048, 1}", 2),
        ("{slices, 16, 4,", "{slices, 4, 4,", 1),
        ("64 * rm + 16 * i", "16 * rm + 4 * i", 1),
        ("1, slices, 16, 32 * TILE", "1, slices, 4, 32 * TILE", 1),
    ):
        if text.count(old) != expected:
            raise ValueError(f"Unexpected d1 matrix layout near {old!r}")
        text = text.replace(old, new)
    return text


def short_host(source):
    def change(before, after):
        nonlocal source
        if source.count(before) != 1:
            raise ValueError(f"Unexpected d1 host near {before!r}")
        source = source.replace(before, after)

    change('#include "d1_acc16.hpp"', '#include "d1_acc16.hpp"\n#include "d1_small.hpp"')
    # Apps belong to their XRT context. Both paths can use the same buffers,
    # including the prepacked weights. Only exchange contexts between passes.
    change("    stage_timer T;", """    stage_timer T;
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
    }""")
    change("        bo_maker = mm_mgr->create_app();", """        if (!ll.ready || D != 2048 || I != 7680)
            throw std::runtime_error("Short d1 kernel requires d1-2B with control-packet switching");
        short_mgr = short_attn = npu->register_xclbin(utils::path_join(d, "short.xclbin"));
        if (!short_ll.ensure(short_mgr, utils::path_join(d, "short.switches")))
            throw std::runtime_error("Cannot load short d1 switches");
        bo_maker = mm_mgr->create_app();""")
    change("        pipeline(steps, P.size());", """        if (S.size() == 1 && S[0].n <= 128) {
            swap_contexts();
            try { pipeline(steps, P.size()); }
            catch (...) { swap_contexts(); throw; }
            swap_contexts();
        } else pipeline(steps, P.size());""")
    # Keep all five d1 projections, their order, activations and K dimensions.
    start = source.index("        switch (kind) {", source.index("    npu_app& mm_app"))
    end = source.index("            case V_PATCH:", start)
    projections = source[start:end].replace("d1_acc16::", "d1_small::")
    source = source[:start] + """        if (short_pass) {
            rows = 128;
""" + projections + """            default: throw std::runtime_error("Unsupported short projection");
            }
            return a;
        }
""" + source[start:]
    change("            ll.window(mm_mgr, hops, \"attn_then_mm\");\n            hops[0].runs.clear();\n"
           "        };\n#endif\n        for (const seq_rows& s : S) {",
           "            (short_pass ? short_ll : ll).window(mm_mgr, hops, \"attn_then_mm\");\n"
           "            hops[0].runs.clear();\n        };\n#endif\n        for (const seq_rows& s : S) {")

    # QKV is still running on the NPU. Its gate depends only on the input H.
    # Four accumulators reuse each load while preserving each dot product's order.
    change("        runs.back().start();\n        return runs;", """        runs.back().start();
        if (short_pass && kind == MM_QKV) {
            #pragma omp parallel for num_threads(host_threads()) schedule(static)
            for (int r = 0; r < (int)pt.live; ++r) {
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
        }
        return runs;""")
    change("            // the gate reads", "            if (short_pass) continue;\n            // the gate reads")
    # The qk host still clears all padding. Only real rows need to be read.
    i = source.index("    void qk_host(")
    j = source.index("    void pack_seqs(", i)
    qk = source[i:j]
    change(qk, qk.replace("(size_t)pt.rows * W * 2", "(size_t)(short_pass ? pt.live : pt.rows) * W * 2"))
    return source
