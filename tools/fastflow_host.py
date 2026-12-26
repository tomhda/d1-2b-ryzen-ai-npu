"""Build the optional AVX-512 host from the pinned FastFlowLM development kit."""

from pathlib import Path


def optimize(source):
    """Edit only the verified temporary checkout, failing closed on source changes."""
    def change(before, after, count=1):
        nonlocal source
        if source.count(before) != count:
            raise ValueError(f"Unexpected FastFlowLM source near {before!r}")
        source = source.replace(before, after)

    # Keep all NPU shapes and the full Q/K mask. Only the very last part can lose
    # rows. Earlier sequences and any holes between them retain the original layout.
    change("struct part { uint32_t r0, rows, y0; };", """struct part {
        uint32_t r0, rows, y0;
        uint32_t live = rows;
        part host() const { return {r0, live, y0, live}; }
    };""")
    change("const std::vector<part> P = parts_of(Rp);", """auto P = parts_of(Rp);
        const uint32_t end = (S.back().r0 + S.back().n + 7) / 8 * 8;
        P.back().live = end - P.back().r0;
        // The initial norm_pack has zeroed the tail. Keep it zero for this pass.
        if (end < Rp)
            xp.sync_range_to_device_exact(d1_acc16::x_bytes(end, D), d1_acc16::x_bytes(Rp - end, D));""")
    change("xp.sync_range_to_device_exact(off, d1_acc16::x_bytes(pt.rows, D))",
           "xp.sync_range_to_device_exact(off, d1_acc16::x_bytes(pt.live, D))")
    change("conv_host(L, pt,", "conv_host(L, pt.host(),")
    change("o_gate_host(pt,", "o_gate_host(pt.host(),")
    change("post_host(pt,", "post_host(pt.host(),", 2)

    # Preserve the original sum order, both bfloat16 roundings and the RoPE math.
    # This loop is per vision head, so process its 64 channels in four vectors.
    change("for (int i = 0; i < 64; i++) a[i] = bf2f(f2bf(bf2f(f2bf(a[i] * r)) * w[i]));",
           """auto rounded = [](__m512 x) {
                const auto u = _mm512_castps_si512(x);
                const auto one = _mm512_set1_epi32(1);
                const auto lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), one);
                const auto bias = _mm512_add_epi32(_mm512_set1_epi32(0x7fff), lsb);
                const auto bits = _mm512_add_epi32(u, bias);
                return _mm512_castsi512_ps(_mm512_and_si512(bits, _mm512_set1_epi32(-65536)));
            };
            for (int i = 0; i < 64; i += 16) {
                const auto v = rounded(_mm512_mul_ps(_mm512_loadu_ps(a + i), _mm512_set1_ps(r)));
                _mm512_storeu_ps(a + i, rounded(_mm512_mul_ps(v, _mm512_loadu_ps(w + i))));
            }""")
    return source


def compile_host(run, work: Path, flags, *, short=False, medium=False):
    kit = Path("flm/flm-dev-kit/FLM_DLL")
    detail = kit / "detail/lfm3_npu"
    engine = work / detail / "d1_npu.cpp"
    source = optimize(engine.read_text(encoding="utf-8"))
    if short:
        if __package__:
            from .fastflow_short import short_header, short_host
        else:
            from fastflow_short import short_header, short_host
        header = engine.with_name("d1_acc16.hpp").read_text(encoding="utf-8")
        engine.with_name("d1_small.hpp").write_text(short_header(header), encoding="utf-8")
        if medium:
            engine.with_name("d1_mid.hpp").write_text(short_header(header, rows=256), encoding="utf-8")
        source = short_host(source, medium=medium)
    engine.write_text(source, encoding="utf-8")
    # Match the upstream static aiebu runtime. Compile readout separately with
    # precise arithmetic so the vendor engine's /fp:fast never changes logits.
    common = [*flags, "/MT", f"/I{kit / 'include'}", "/Iflm/src/include"]
    bridge = Path(__file__).resolve().parents[1] / "native/fastflow.cpp"
    run("cl.exe", *common, "/arch:AVX2", "/DD1_SOURCE_HOST", "/c", bridge)
    run("cl.exe", *common, "/arch:AVX512", "/fp:fast", "/DUSEAVX2=1", "/openmp", "/bigobj",
        "/LD", detail / "d1_npu.cpp", detail / "d1_lfm2.cpp", "fastflow.obj", "/link", "/Brepro",
        "/LIBPATH:flm/src/lib/xrt", "xrt_coreutil.lib", "q4_npu_eXpress.lib", "aiebu_static.lib",
        "/OUT:d1_fastflow.dll")
