#pragma once
#include <cstring>

// Each gate/up half consists of 7680 useful BF16s and 512 padded channels.
// Read both halves of the paired result without a separate split. Ensure
// that the new down projection receives exactly zero in padded columns.
struct PackedSwiGLU {
    struct Rows {
        const uint16_t *pair;
        const float *silu;
        uint16_t *out;
        size_t rows;
        static constexpr size_t block = 4;
        static_assert(SwiGLU::Work::block >= 7680);
        static void compute(void *raw, size_t id) noexcept {
            auto &w = *static_cast<Rows *>(raw);
            for (size_t i = id * block; i < std::min(w.rows, (id + 1) * block); ++i) {
                auto *dst = w.out + i * 8192;
                auto *gate = w.pair + i * 16384;
                SwiGLU::Work single{gate, gate + 8192, w.silu, dst, 7680};
                SwiGLU::Work::compute(&single, 0);
                std::memset(dst + 7680, 0, 512 * sizeof(uint16_t));
            }
        }
    };
    OrtStatusPtr ComputeV2(OrtKernelContext *ctx) noexcept {
        try {
            Ort::KernelContext c(ctx);
            auto pair = c.GetInput(0), lut = c.GetInput(1);
            auto shape = pair.GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 3 || shape[0] != 1 || shape[1] < 1 || shape[1] > 4096 ||
                shape[2] != 16384 ||
                lut.GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{65536})
                throw std::invalid_argument("PackedSwiGLU expects [1,S,16384] and a 65536-entry table");
            shape[2] = 8192;
            Rows rows{pair.GetTensorData<uint16_t>(), lut.GetTensorData<float>(),
                      c.GetOutput(0, shape).GetTensorMutableData<uint16_t>(), size_t(shape[1])};
            c.ParallelFor(Rows::compute, (rows.rows + Rows::block - 1) / Rows::block, 0, &rows);
            return nullptr;
        } catch (const std::exception &e) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, e.what());
        } catch (...) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, "PackedSwiGLU failed");
        }
    }
};

struct UnpackKQV {
    struct Rows {
        const uint16_t *src;
        float *k, *q, *v;
        size_t rows;
        static constexpr size_t block = 8;
        static void expand(float *dst, const uint16_t *src, size_t count) noexcept {
            for (size_t i = 0; i < count; i += 16) {
                auto u =
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i)));
                _mm512_storeu_si512(dst + i, _mm512_slli_epi32(u, 16));
            }
        }
        static void compute(void *raw, size_t id) noexcept {
            auto &w = *static_cast<Rows *>(raw);
            for (size_t i = id * block; i < std::min(w.rows, (id + 1) * block); ++i) {
                const auto *x = w.src + i * 3072;
                expand(w.k + i * 512, x, 512);
                expand(w.q + i * 2048, x + 512, 2048);
                expand(w.v + i * 512, x + 2560, 512);
            }
        }
    };
    OrtStatusPtr ComputeV2(OrtKernelContext *ctx) noexcept {
        try {
            Ort::KernelContext c(ctx);
            auto pair = c.GetInput(0);
            auto shape = pair.GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 3 || shape[0] != 1 || shape[1] < 1 || shape[1] > 4096 || shape[2] != 3072)
                throw std::invalid_argument("UnpackKQV expects [1,S,3072]");
            auto output = [&](int i, int w) {
                shape[2] = w;
                return c.GetOutput(i, shape).GetTensorMutableData<float>();
            };
            Rows rows{pair.GetTensorData<uint16_t>(), output(0, 512), output(1, 2048), output(2, 512),
                      size_t(shape[1])};
            c.ParallelFor(Rows::compute, (rows.rows + Rows::block - 1) / Rows::block, 0, &rows);
            return nullptr;
        } catch (const std::exception &e) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, e.what());
        } catch (...) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, "UnpackKQV failed");
        }
    }
};

template <typename Kernel, bool KQV>
struct JointOp : Ort::CustomOpBase<JointOp<Kernel, KQV>, Kernel, true> {
    const char *GetName() const { return KQV ? "UnpackKQV" : "PackedSwiGLU"; }
    size_t GetInputTypeCount() const { return KQV ? 1 : 2; }
    size_t GetOutputTypeCount() const { return KQV ? 3 : 1; }
    ONNXTensorElementDataType GetInputType(size_t i) const {
        return i == 0 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }
    ONNXTensorElementDataType GetOutputType(size_t) const {
        return KQV ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
    }
    OrtStatusPtr CreateKernelV2(const OrtApi &api, const OrtKernelInfo *, void **ptr) const noexcept {
        int cpu[4];
        __cpuidex(cpu, 7, 0);
        constexpr int required = (1 << 16) | (1 << 30);
        if ((cpu[1] & required) != required || (_xgetbv(0) & 0xe6) != 0xe6)
            return api.CreateStatus(ORT_FAIL, "Packed projections require AVX-512F and AVX-512BW");
        *ptr = new (std::nothrow) Kernel;
        return *ptr ? nullptr : api.CreateStatus(ORT_FAIL, "Cannot create packed projection kernel");
    }
};