// Optional C ABI for the FastFlowLM XRT engine. Keep STL objects on the C++ side.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "models/d1/flm/aie2p/d1_npu.hpp"

namespace {
constexpr int width = 2048;
constexpr int vocab = 128000;

constexpr int image_token = 125030;

struct Session {
    Q4NX weights;
    flm_rt::device device{0};
    npu_xclbin_manager manager{npu_device::device_npu2, &device, false};
    d1_npu engine;
    std::vector<buffer<bf16>> vision;

    explicit Session(const LM_Config& cfg)
        : weights(cfg.model_path), engine(cfg, &manager, 4096) {
        engine.load_weights(weights);
        if (engine.hidden_size() != width) throw std::runtime_error("Unexpected d1 hidden size");
    }
};

// A set retains its own attention boundaries even when multiple sets share one submission.
struct Set {
    int length, questions, columns, image_pos;
    const int *ids, *edges, *slots, *codes;
    float* logits;
};

void require(bool valid) {
    if (!valid) throw std::invalid_argument("Invalid d1 input or output layout");
}

thread_local std::string error;
#define API extern "C" __declspec(dllexport)
#define ON_ERROR(ret) \
    catch (const std::exception& e) { error = e.what(); return ret; } \
    catch (...) { error = "FastFlowLM native exception"; return ret; }
}

API const char* d1_error() { return error.c_str(); }

API Session* d1_create(const char* pkg, const char* root) try {
    LM_Config cfg;
    cfg.model_path = pkg;
    // The d1:2b entry in FastFlowLM's catalog shares the d1-Omni-2B kernels.
    cfg.model_name = "D1-Omni-2B-NPU2";
    cfg.exec_path = root;
    std::ifstream file(std::filesystem::path(pkg) / "config.json");
    cfg._json_config = nlohmann::json::parse(file);
    return new Session(cfg);
} ON_ERROR(nullptr)

API void d1_destroy(Session* session) { delete session; }

API int d1_prepare_vision(Session* s, const char* path) try {
    s->engine.load_vision(path);
    return 0;
} ON_ERROR(-1)

API int d1_encode_image_grid(Session* s, const uint16_t* pixels, int count, int gh, int gw) try {
    require(s && pixels && gh >= 2 && gw >= 2 && gh % 2 == 0 && gw % 2 == 0);
    const auto patches = static_cast<int64_t>(gh) * gw;
    require(patches >= 256 && patches <= 6400 && count == patches * 1536);
    s->vision.clear();
    auto vision = s->engine.encode_images({d1_image{gh, gw, reinterpret_cast<const bf16*>(pixels)}});
    require(vision.size() == 1 && vision[0].size() == static_cast<size_t>(patches / 4) * width);
    s->vision = std::move(vision);
    return 0;
} ON_ERROR(-1)

// Keep the original 640x384 entry point for existing Python clients.
API int d1_encode_image(Session* s, const uint16_t* pixels, int count) {
    return d1_encode_image_grid(s, pixels, count, 24, 40);
}

API int d1_run(Session* s, const Set* sets, int count) try {
    require(s && sets && count > 0 && count <= 16);
    std::vector<d1_sequence> seqs(count);
    int rows = 0;
    for (int b = 0; b < count; ++b) {
        const auto& a = sets[b];
        require(a.length > 0 && a.length <= 4096 && a.questions > 0 && a.questions <= 16);
        require(a.columns > 0 && a.columns <= vocab && a.ids && a.edges && a.slots && a.codes && a.logits);
        rows += (a.length + 255) / 256 * 256;
        require(rows <= 4096);
        auto& seq = seqs[b];
        seq.ids.assign(a.ids, a.ids + a.length);
        seq.edges.assign(a.edges, a.edges + a.questions + 1);
        seq.rows.assign(a.slots, a.slots + a.questions);
        for (int id : seq.ids) require(id >= 0 && id < vocab);
        for (int j = 0; j < a.columns; ++j) require(a.codes[j] >= 0 && a.codes[j] < vocab);
        require(seq.edges.front() >= 0 && seq.edges.back() == a.length);
        for (int i = 0; i < a.questions; ++i)
            require(seq.edges[i] <= seq.rows[i] && seq.rows[i] < a.length && seq.rows[i] + 1 == seq.edges[i + 1]);
        if (a.image_pos != -1) {
            require(!s->vision.empty());
            const int image_rows = static_cast<int>(s->vision[0].size() / width);
            require(a.image_pos >= 0 && a.image_pos <= a.length - image_rows);
            require(std::count(seq.ids.begin(), seq.ids.end(), image_token) == image_rows);
            for (int i = 0; i < image_rows; ++i) require(seq.ids[a.image_pos + i] == image_token);
            seq.embeds.push_back({a.image_pos, image_rows, s->vision[0].data()});
        }
    }

    const auto hidden = s->engine.encode_rows(seqs);
    for (int b = 0; b < count; ++b) {
        const auto& a = sets[b];
        for (int i = 0; i < a.questions; ++i) {
            const auto& y = hidden.at(b).at(i);
            require(y.size() == width);
            // All supported question types only need their option tokens and aliases.
            for (int j = 0; j < a.columns; ++j) {
                const auto* w = s->engine.embedding_row(a.codes[j]);
                float acc = 0;
                for (int t = 0; t < width; ++t) acc += float(w[t]) * float(y[t]);
                a.logits[i * a.columns + j] = acc;
            }
        }
    }
    return 0;
} ON_ERROR(-1)
