#pragma once

#include "models/runtime.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace mako::models {

// The Qwen text encoders the image and video models condition on, from the original BF16 safetensors (the language
// model's tensors under model.language_model., language_model. or model.): Qwen3-VL's text part (grouped key / value
// heads, QK norms, rotary positions the same on the three axes for text), and Qwen3.5's hybrid of gated delta rule
// layers and gated attention. The weights live in this runtime alone, so an engine frees them by dropping it.
class QwenText final : public TransformerRuntime {
public:
    struct Options {
        float theta = 0;     // the rotary base where no config.json gives one (0: 5e6)
        uint32_t layers = 0; // keep only the first `layers` (0: all): a model read at a tapped layer needs no more
    };
    // The safetensors in `dir` (a directory, or one file), its config.json beside them when there is one.
    QwenText(const std::string& dir, mtl::Context& ctx, gpu::Telemetry telemetry, const Options& opts);
    QwenText(const std::string& dir, mtl::Context& ctx, gpu::Telemetry telemetry = gpu::Telemetry::off);

    const char* name() const override { return "text encoder"; }

    // An image in the sequence (Qwen3-VL): its merged tokens from `first` (rows * cols of them, row-major over the
    // merged grid), their features [rows * cols][E] in place of the pad tokens' embeddings, and the DeepStack
    // features [rows * cols][E] added to the hidden states after each of the first layers, one per layer. The
    // image's rotary positions are three-axis: the time axis at the position before it, the height and width axes
    // offset by the token's row and column; the text after it continues from the larger of rows and columns on.
    struct Vision {
        uint32_t first = 0, rows = 0, cols = 0;
        std::span<const float> embeds;
        std::vector<std::span<const float>> deepstack;
    };
    // Rows [drop, n) of the last layer's output before the final norm ([n - drop][E]) or after it (normed), or with
    // taps, of the hidden states listed (0: the embeddings, i: layer i's output), [n - drop][taps][E].
    std::vector<float> encode(std::span<const int32_t> ids, uint32_t drop, std::span<const uint32_t> taps = {},
                              bool normed = false, std::span<const Vision> vision = {});
    uint32_t width() const { return E_; }

    // Generation (Qwen3-VL's language model): its head from a safetensors file holding lm_head.weight.
    void load_head(const std::string& path);
    // A PEFT LoRA directory (adapter_config.json, adapter_model.safetensors) for the language model, kept beside its
    // matrices and applied only by generate() with `adapter` set; the vision tower's modules are skipped. Returns
    // the matrices adapted.
    uint32_t load_adapter(const std::string& dir);
    // Picks the token after `logits`; draft >= 0: the guess being checked there, to be returned with the
    // probability the sampler gives it (else a token drawn as if the guess had been ruled out), so drafting leaves
    // what is picked distributed as without it. Negative: stop.
    using Next = std::function<int32_t(std::span<const float> logits, int32_t draft)>;
    // Continues `prompt`: next() picks each token. draft > 0: up to that many (at most kMaxDraft) guessed tokens
    // follow each one through the model in the same pass, from what followed an earlier occurrence of the last few
    // tokens in the prompt or the output. Returns the tokens picked, at most max_new.
    static constexpr uint32_t kMaxDraft = 3;
    std::vector<int32_t> generate(std::span<const int32_t> prompt, uint32_t max_new, const Next& next, bool adapter,
                                  uint32_t draft = 0);
    // Draft tokens run since construction, and the passes that ran them.
    uint64_t drafted() const { return drafted_; }
    uint64_t verify_passes() const { return verify_passes_; }
    static constexpr uint32_t kDeepstack = 3; // layers an image's DeepStack features go into
    uint32_t layers() const { return uint32_t(layers_.size()); }
    bool qwen35() const { return qwen35_; }

private:
    struct Layer {
        Tensor attn_norm, q, k, v, o, q_norm, k_norm, ffn_norm, gate, up, down;
        // A gated delta rule layer (Qwen3.5's linear attention): q | k | v in one matrix (q), its causal convolution,
        // the output gate z, b | a for the update and decay, the decay's parameters; o its output, q_norm the gated
        // norm's scale.
        bool linear = false;
        Tensor conv, z, ba, a_log, dt_bias;
    };
    void load(const std::string& dir, const Options& opts);
    // A gated delta rule layer and a gated attention layer (Qwen3.5) from xn, into y.
    void linear_layer(MTL::ComputeCommandEncoder*& enc, const Layer& L, MTL::Buffer* xn, MTL::Buffer* y, uint32_t T);
    void gated_attention(MTL::ComputeCommandEncoder*& enc, const Layer& L, MTL::Buffer* xn, MTL::Buffer* y, uint32_t T,
                         MTL::Buffer* cs);
    // generate()'s pass over tokens at positions pos0 on: their keys and values into the cache (cap rows a head), the
    // last `rows` tokens' logits into `logits`.
    void pass(std::span<const int32_t> ids, uint32_t pos0, uint32_t cap, std::span<float> logits, uint32_t rows);
    uint64_t drafted_ = 0, verify_passes_ = 0;
    // Rows of the token embedding table (BF16, read from the file).
    void embed(std::span<const int32_t> ids, float* out) const;

    safetensors::Files files_;
    safetensors::Files::Ref embd_;
    std::vector<Layer> layers_;
    Tensor norm_;
    uint32_t E_ = 0, heads_ = 0, kv_ = 0;
    float eps_ = 1e-6f, theta_ = 5e6f;
    // Qwen3.5: zero-centred norms, attention heads head_ wide with an output gate and the first rot_ values rotated,
    // and the delta rule's key and value heads (of 128).
    bool qwen35_ = false;
    uint32_t head_ = kHeadDim, rot_ = kHeadDim, key_heads_ = 0, value_heads_ = 0;

    // Generation: the head, an adapter's matrices beside each layer's (down [rank][k], up [n][rank] scaled, the rank
    // padded to 64), whether they apply, and the cache.
    Tensor lm_head_;
    enum { kSideQ, kSideK, kSideV, kSideO, kSideGate, kSideUp, kSideDown, kSides };
    struct Side {
        Tensor down, up;
    };
    std::vector<std::array<Side, kSides>> side_;
    // A layer's q | k | v and gate | up downs as one matrix each (none where a module is not adapted).
    std::vector<Tensor> side_qkv_, side_gu_;
    uint32_t side_rows_ = 0; // the most adapter rows of a layer
    bool side_on_ = false;
    std::vector<MTL::Buffer*> cache_k_, cache_v_;
};

} // namespace mako::models
