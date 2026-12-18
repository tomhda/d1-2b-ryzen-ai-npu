// CPU bridge between the two BF16 NPU projections and down_proj.
// Each BF16 gate indexes the exact FP32 activation for this ORT build.
// Keep the product in FP32 until the single round-to-nearest-even step.
#pragma once
#include <immintrin.h>

struct SwiGLU {
    struct Work {
        const uint16_t *gate, *up;
        const float *silu;
        uint16_t *out;
        size_t count;
        static constexpr size_t block = 32768;

        static void compute(void *raw, size_t id) noexcept {
            const auto &w = *static_cast<Work *>(raw);
            const size_t end = std::min(w.count, (id + 1) * block);
            // All supported tensors and blocks have a multiple of 16 elements.
            for (size_t i = id * block; i < end; i += 16) {
                const auto idx = _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(w.gate + i)));
                const auto up = _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(w.up + i)));
                const auto activation = _mm512_i32gather_ps(idx, w.silu, 4);
                const auto product = _mm512_mul_ps(activation, _mm512_castsi512_ps(_mm512_slli_epi32(up,16)));
                const auto bits = _mm512_castps_si512(product);
                const auto lsb = _mm512_and_si512(_mm512_srli_epi32(bits,16), _mm512_set1_epi32(1));
                const auto sum = _mm512_add_epi32(bits, _mm512_add_epi32(_mm512_set1_epi32(0x7fff), lsb));
                // Do not turn a NaN payload into a finite value by rounding.
                const auto nan = _mm512_cmp_ps_mask(product, product, _CMP_UNORD_Q);
                const auto rounded = _mm512_mask_mov_epi32(sum, nan, _mm512_set1_epi32(0x7fc00000));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(w.out + i),
                                    _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded,16)));
            }
        }
    };
    OrtStatusPtr ComputeV2(OrtKernelContext *ctx) noexcept {
        try {
            Ort::KernelContext c(ctx);
            auto gate = c.GetInput(0), up = c.GetInput(1), lookup = c.GetInput(2);
            auto shape = gate.GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 3 || shape[0] != 1 || shape[1] < 1 || shape[1] > 4096 ||
                shape[2] != 7680 || up.GetTensorTypeAndShapeInfo().GetShape() != shape ||
                lookup.GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{65536})
                throw std::invalid_argument("SwiGLU expects two [1,S,7680] tensors and a 65536-entry table");
            Work w{gate.GetTensorData<uint16_t>(), up.GetTensorData<uint16_t>(),
                   lookup.GetTensorData<float>(), c.GetOutput(0,shape).GetTensorMutableData<uint16_t>(),
                   size_t(shape[1]) * 7680};
            c.ParallelFor(Work::compute, (w.count + Work::block - 1) / Work::block, 0, &w);
            return nullptr;
        } catch (const std::exception &e) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, e.what());
        } catch (...) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, "SwiGLU failed");
        }
    }
};

struct SwiGLUOp : Ort::CustomOpBase<SwiGLUOp, SwiGLU, true> {
    SwiGLUOp() {
        // ORT can recycle up_proj after its last consumer. Each worker reads
        // both operands before writing, and no two workers share an element.
        GetMayInplace = [](int **in, int **out) -> size_t {
            static int input = 1, output = 0;
            *in = &input;
            *out = &output;
            return 1;
        };
        ReleaseMayInplace = [](int *, int *) {};  // static, process-lifetime map
    }
    const char *GetName() const { return "SwiGLU"; }
    size_t GetInputTypeCount() const { return 3; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t i) const {
        return i == 2 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
    }
    ONNXTensorElementDataType GetOutputType(size_t) const {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
    }
    OrtStatusPtr CreateKernelV2(const OrtApi &api, const OrtKernelInfo *, void **ptr) const noexcept {
        int cpu[4];
        __cpuidex(cpu, 7, 0);
        constexpr int required = (1 << 16) | (1 << 30);
        if ((cpu[1] & required) != required || (_xgetbv(0) & 0xe6) != 0xe6)
            return api.CreateStatus(ORT_FAIL, "Fused SwiGLU requires AVX-512F and AVX-512BW");
        *ptr = new (std::nothrow) SwiGLU;
        return *ptr ? nullptr : api.CreateStatus(ORT_FAIL, "Cannot create SwiGLU kernel");
    }
};
