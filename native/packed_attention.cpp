// d1-2B set attention on a single unpadded prefill. State tokens see every
// key. Question tokens see the state and every token of their own question.
#define ORT_API_MANUAL_INIT
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <onnxruntime_cxx_api.h>
#include <stdexcept>
#include <vector>
#include <intrin.h>
#include "swiglu.h"
#include "packed.h"

namespace {
constexpr int D = 128, H = 16, G = 4;
constexpr unsigned char model[] = {
#include "tile_model.inc"
};
constexpr unsigned char window_model[] = {
#include "window_model.inc"
};
struct Tile {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "d1"};
    Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Session session{nullptr};
    // Use the same FP32 operations as the CPU fallback. Parallelism belongs
    // to the outer session so each tile executes on just one worker.
    explicit Tile(bool window) {
        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(1).SetInterOpNumThreads(1).EnableCpuMemArena();
        so.AddConfigEntry("session.intra_op.allow_spinning", "0");
        session = Ort::Session(env, window ? window_model : model,
                               window ? sizeof(window_model) : sizeof(model), so);
    }
    Ort::Value matrix(float *data, int rows, int cols) {
        int64_t dims[] = {rows, cols};
        return Ort::Value::CreateTensor<float>(cpu, data, size_t(rows) * cols, dims, 2);
    }
    void run(float *q, float *k, float *v, float *mask, float *y, int rows, int cols) {
        Ort::Value in[] = {matrix(q, rows, D), matrix(k, cols, D), matrix(v, cols, D),
                           matrix(mask, rows, cols)};
        auto out = matrix(y, rows, D);
        const char *names[] = {"q", "k", "v", "mask"};
        const char *onames[] = {"out"};
        session.Run(Ort::RunOptions{nullptr}, names, in, 4, onames, &out, 1);
    }
    void window(float *q, float *k, float *v, float *y, float *cache, int rows, int past) {
        int32_t total = rows + past, last = total - 1;
        int64_t one = 1;
        auto input = [&](float *a, int d) {
            int64_t dims[] = {1, rows, d};
            return Ort::Value::CreateTensor<float>(cpu, a, size_t(rows) * d, dims, 3);
        };
        auto kv = [&](float *a, int n) {
            int64_t dims[] = {1, 1, n, D};
            return Ort::Value::CreateTensor<float>(cpu, a, size_t(n) * D, dims, 4);
        };
        Ort::Value in[] = {
            input(q, 4 * D), input(k, D), input(v, D), kv(k - past * D, past), kv(v - past * D, past),
            Ort::Value::CreateTensor<int32_t>(cpu, &last, 1, &one, 1),
            Ort::Value::CreateTensor<int32_t>(cpu, &total, 1, nullptr, 0)};
        Ort::Value out[] = {input(y, 4 * D), kv(cache, total), kv(cache + total * D, total)};
        const char *names[] = {"q", "k", "v", "pk", "pv", "last", "total"};
        const char *onames[] = {"out", "key", "val"};
        session.Run(Ort::RunOptions{nullptr}, names, in, 7, onames, out, 3);
    }
};

struct Block {
    int start, rows, cols, keep, skip;
    std::vector<float> mask;
};

// Retain the original FP32 reduction groups. Drop only complete, masked
// 128-key blocks between state and question, and multiples of 16 at the
// right edge. Each tile still masks all other questions in retained blocks.
std::vector<Block> plan(const int64_t *ids, int s, int tile) {
    int state = 0;
    while (state < s && ids[state] == -1)
        ++state;
    int last = 0;
    for (int i = 0; i < s; i++) {
        if (i < state)
            continue;
        if (ids[i] < 1 || ids[i] > 12 || (ids[i] != last && ids[i] != last + 1))
            throw std::invalid_argument("Expected contiguous question groups 1..N");
        last = int(ids[i]);
    }
    if (last == 0 || state == 0)
        throw std::invalid_argument("Missing state or question tokens");

    std::vector<Block> blocks;
    auto add = [&](int begin, int end, bool all) {
        if (begin == end)
            return;
        int parts = (end - begin + tile - 1) / tile;
        for (int i = 0; i < parts; ++i) {
            int a = begin + (end - begin) * i / parts;
            int b = begin + (end - begin) * (i + 1) / parts;
            int left = a, right = b;
            if (!all) {
                while (left > state && ids[left - 1] == ids[a])
                    --left;
                while (right < s && ids[right] == ids[b - 1])
                    ++right;
                if (a < state)
                    right = s;
            }
            int aligned = (state + 127) / 128 * 128;
            int gap = all ? 0 : std::max(0, left / 128 * 128 - aligned);
            int cols = all ? s : s - gap - (s - right) / 16 * 16;
            int keep = gap ? aligned : cols;
            blocks.push_back({a, b - a, cols, keep, gap});
            auto &mask = blocks.back().mask;
            mask.resize((b - a) * cols, 0.0f);
            if (!all) {
                for (int r = std::max(a, state); r < b; ++r) {
                    float *row = mask.data() + (r - a) * cols;
                    for (int j = state; j < cols; ++j)
                        if (ids[r] != ids[j < keep ? j : j + gap])
                            row[j] = std::numeric_limits<float>::lowest();
                }
            }
        }
    };
    if (last == 1) {
        add(0, s, true);
    } else if (state == 1) {
        // Keep the state with the first question. A single query row can
        // select a matrix-vector kernel with a different rounding order.
        add(0, s, false);
    } else {
        add(0, state, true);
        add(state, s, false);
    }
    return blocks;
}

struct Work {
    Tile &tile;
    std::vector<Block> &blocks;
    const float *q, *k, *v;
    float *y, *present_k, *present_v;
    int s, size;
    std::mutex mutex;
    std::exception_ptr err;

    // Each local tile uses the original ORT causal kernel and the 256
    // preceding tokens. External cache outputs still cover the full input.
    void window(int g) {
        float *keys = present_k + g * s * D, *values = present_v + g * s * D;
        for (int i = 0; i < s; ++i) {
            memcpy(keys + i * D, k + (i * G + g) * D, D * sizeof(float));
            memcpy(values + i * D, v + (i * G + g) * D, D * sizeof(float));
        }
        thread_local std::vector<float> buf;
        const int capacity = size + 1;
        const size_t space = (8 * capacity + 2 * (capacity + 256)) * D;
        if (buf.size() < space)
            buf.resize(space);
        float *query = buf.data(), *out = query + 4 * capacity * D, *temp = out + 4 * capacity * D;
        for (int start = 0; start < s;) {
            // Avoid a final single-row decode with a different reduction order.
            int rows = s - start == size + 1 ? size + 1 : std::min(size, s - start);
            int base = (start * H + g * 4) * D;
            for (int i = 0; i < rows; ++i)
                memcpy(query + i * 4 * D, q + base + i * H * D, 4 * D * sizeof(float));
            tile.window(query, keys + start * D, values + start * D, out, temp, rows,
                        std::min(256, start));
            for (int i = 0; i < rows; ++i)
                memcpy(y + base + i * H * D, out + i * 4 * D, 4 * D * sizeof(float));
            start += rows;
        }
    }

    // The four query heads in a group share K/V. Pack once per group,
    // without materializing repeated [S, 2048] key and value tensors.
    void group(int g) {
        thread_local std::vector<float> buf;
        const size_t n = s * D, m = std::min(s, size) * D;
        if (buf.size() < 4 * n + 2 * m)
            buf.resize(4 * n + 2 * m);
        float *keys = buf.data(), *values = keys + n, *pk = values + n, *pv = pk + n;
        float *query = pv + n, *out = query + m;
        for (int i = 0; i < s; ++i) {
            memcpy(keys + i * D, k + (i * G + g) * D, D * sizeof(float));
            memcpy(values + i * D, v + (i * G + g) * D, D * sizeof(float));
        }
        int copied = 0;
        for (auto &b : blocks) {
            if (b.skip) {
                if (copied != b.keep) {
                    memcpy(pk, keys, b.keep * D * sizeof(float));
                    memcpy(pv, values, b.keep * D * sizeof(float));
                    copied = b.keep;
                }
                int src = (b.keep + b.skip) * D;
                size_t bytes = (b.cols - b.keep) * D * sizeof(float);
                memcpy(pk + b.keep * D, keys + src, bytes);
                memcpy(pv + b.keep * D, values + src, bytes);
            }
            for (int h = g * (H / G); h < (g + 1) * (H / G); ++h) {
                int base = (b.start * H + h) * D;
                for (int i = 0; i < b.rows; ++i)
                    memcpy(query + i * D, q + base + i * H * D, D * sizeof(float));
                tile.run(query, b.skip ? pk : keys, b.skip ? pv : values,
                         b.mask.data(), out, b.rows, b.cols);
                for (int i = 0; i < b.rows; ++i)
                    memcpy(y + base + i * H * D, out + i * D, D * sizeof(float));
            }
        }
    }
    static void compute(void *raw, size_t id) noexcept {
        auto &a = *static_cast<Work *>(raw);
        try {
            if (a.present_k)
                a.window(int(id));
            else
                a.group(int(id));
        } catch (...) {
            std::lock_guard lock(a.mutex);
            if (!a.err)
                a.err = std::current_exception();
        }
    }
};

template <bool Window> struct Kernel {
    Tile tile;
    int size;
    Kernel(const OrtKernelInfo *info) : tile(Window) {
        auto rows = Ort::ConstKernelInfo(info).GetAttribute<int64_t>("tile_size");
        if (rows < 32 || rows > 512 || (Window && rows % 128 != 0))
            throw std::invalid_argument("Unexpected tile size");
        size = int(rows);
    }
    OrtStatusPtr ComputeV2(OrtKernelContext *ctx) noexcept {
        try {
            Ort::KernelContext c(ctx);
            auto shape = c.GetInput(0).GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 3 || shape[0] != 1 || shape[2] != H * D || shape[1] < 2 ||
                shape[1] > 4096)
                throw std::invalid_argument("Expected query [1,S,2048], 2 <= S <= 4096");
            int s = int(shape[1]);
            for (int i = 1; i < (Window ? 4 : 5); ++i) {
                auto dims = i < 3 ? std::vector<int64_t>{1, s, G * D} : std::vector<int64_t>{1, s};
                if (c.GetInput(i).GetTensorTypeAndShapeInfo().GetShape() != dims)
                    throw std::invalid_argument("Unexpected key, value or mask shape");
            }
            const auto *mask = c.GetInput(Window ? 3 : 4).GetTensorData<int64_t>();
            if (!std::all_of(mask, mask + s, [](int64_t x) { return x == 1; }))
                throw std::invalid_argument("Packed attention requires one unpadded sequence");
            std::vector<Block> blocks;
            float *pk = nullptr, *pv = nullptr;
            if constexpr (Window) {
                std::vector<int64_t> dims{1, G, s, D};
                pk = c.GetOutput(1, dims).GetTensorMutableData<float>();
                pv = c.GetOutput(2, dims).GetTensorMutableData<float>();
            } else {
                blocks = plan(c.GetInput(3).GetTensorData<int64_t>(), s, size);
            }
            Work w{tile, blocks, c.GetInput(0).GetTensorData<float>(),
                   c.GetInput(1).GetTensorData<float>(), c.GetInput(2).GetTensorData<float>(),
                   c.GetOutput(0, shape).GetTensorMutableData<float>(), pk, pv, s, size};
            c.ParallelFor(Work::compute, G, 0, &w);
            if (w.err)
                std::rethrow_exception(w.err);
            return nullptr;
        } catch (const std::exception &e) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, e.what());
        } catch (...) {
            return Ort::GetApi().CreateStatus(ORT_FAIL, "Packed attention failed");
        }
    }
};
template <bool Window> struct Op : Ort::CustomOpBase<Op<Window>, Kernel<Window>, true> {
    const char *GetName() const { return Window ? "WindowAttention" : "PackedAttention"; }
    size_t GetInputTypeCount() const { return Window ? 4 : 5; }
    size_t GetOutputTypeCount() const { return Window ? 3 : 1; }
    ONNXTensorElementDataType GetInputType(size_t i) const {
        return i < 3 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    }
    ONNXTensorElementDataType GetOutputType(size_t) const {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }
    OrtStatusPtr CreateKernelV2(const OrtApi &api, const OrtKernelInfo *info,
                                void **ptr) const noexcept {
        try {
            *ptr = new Kernel<Window>(info);
            return nullptr;
        } catch (const std::exception &e) {
            return api.CreateStatus(ORT_FAIL, e.what());
        } catch (...) {
            return api.CreateStatus(ORT_FAIL, "failed to create CPU kernel");
        }
    }
};
} // namespace
extern "C" __declspec(dllexport) OrtStatusPtr ORT_API_CALL
RegisterCustomOps(OrtSessionOptions *opts, const OrtApiBase *base) {
    auto *api = base->GetApi(ORT_API_VERSION);
    if (!api)
        return base->GetApi(1)->CreateStatus(ORT_FAIL,
                                             "Rebuild CPU operators against this ONNX Runtime version");
    Ort::InitApi(api);
    try {
        static Op<false> packed;
        static Op<true> window;
        static SwiGLUOp swiglu;
        static JointOp<PackedSwiGLU, false> joint;
        static JointOp<UnpackKQV, true> kqv;
        static Ort::CustomOpDomain dom("d1npu2.cpu");
        static std::once_flag init;
        std::call_once(init, [] {
            dom.Add(&packed);
            dom.Add(&window);
            dom.Add(&swiglu);
            dom.Add(&joint);
            dom.Add(&kqv);
        });
        return api->AddCustomOpDomain(opts, dom);
    } catch (const std::exception &e) {
        return api->CreateStatus(ORT_FAIL, e.what());
    } catch (...) {
        return api->CreateStatus(ORT_FAIL, "Cannot register CPU operators");
    }
}
