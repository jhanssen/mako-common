#include "models/qwen_text.hpp"

#include "gguf/read_pool.hpp"
#include "kernels/args.h"

#include <glaze/glaze.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>

namespace mako::models {

namespace {

using kernels::GateHeadsArgs;
using kernels::GatedRmsArgs;
using kernels::GdnConvArgs;
using kernels::GdnPrepArgs;
using kernels::HeadsArgs;
using kernels::ScanArgs;
using kernels::SwigluArgs;

safetensors::Files open_files(const std::string& path)
{
    auto f = safetensors::Files::open(path);
    if (!f)
        throw std::runtime_error(f.error());
    return std::move(*f);
}

glz::generic read_json_file(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    glz::generic j;
    if (const auto err = glz::read_json(j, text))
        throw std::runtime_error(std::format("{}: {}", path, glz::format_error(err, text)));
    return j;
}

} // namespace

QwenText::QwenText(const std::string& dir, mtl::Context& ctx, gpu::Telemetry telemetry, const Options& opts)
    : TransformerRuntime(ctx, telemetry), files_(open_files(dir))
{
    load(dir, opts);
}

QwenText::QwenText(const std::string& dir, mtl::Context& ctx, gpu::Telemetry telemetry)
    : QwenText(dir, ctx, telemetry, Options{})
{
}

void QwenText::load(const std::string& dir, const Options& opts)
{
    // eps, the rotary base and the model type from the encoder's config, where it has one beside the weights.
    double rot_share = 1.0;
    if (opts.theta > 0)
        theta_ = opts.theta;
    if (std::filesystem::exists(dir + "/config.json")) {
        auto j = read_json_file(dir + "/config.json");
        const auto& t = j.contains("text_config") ? j["text_config"] : j;
        if (t.contains("rms_norm_eps") && t["rms_norm_eps"].is_number())
            eps_ = float(t["rms_norm_eps"].get_number());
        if (t.contains("rope_theta") && t["rope_theta"].is_number())
            theta_ = float(t["rope_theta"].get_number());
        const bool rp = t.contains("rope_parameters");
        if (rp && t["rope_parameters"].contains("rope_theta"))
            theta_ = float(t["rope_parameters"]["rope_theta"].get_number());
        qwen35_ = t.contains("model_type") && t["model_type"].is_string() &&
                  t["model_type"].get_string().starts_with("qwen3_5");
        if (qwen35_ && rp && t["rope_parameters"].contains("partial_rotary_factor"))
            rot_share = t["rope_parameters"]["partial_rotary_factor"].get_number();
    }
    // The language model's tensors, under the full model's prefix or the bare one's.
    std::string p;
    for (const char* prefix : {"model.language_model.", "language_model.", "model."})
        if (files_.find(std::string(prefix) + "embed_tokens.weight")) {
            p = prefix;
            break;
        }
    embd_ = files_.find(p + "embed_tokens.weight");
    if (!embd_ || embd_.tensor->type != gguf::Type::BF16)
        throw std::runtime_error("text encoder: embed_tokens missing or not BF16");
    E_ = uint32_t(embd_.tensor->dims[0]);
    // Qwen3.5 stores its norms' scales zero-centred.
    auto norm_w = [&](const std::string& name) {
        return qwen35_ ? upload_plus_one(files_, name) : upload(files_, name, false);
    };
    for (uint32_t i = 0; !opts.layers || i < opts.layers; ++i) {
        const std::string l = std::format("{}layers.{}.", p, i);
        if (!files_.find(l + "input_layernorm.weight"))
            break;
        Layer t;
        t.attn_norm = norm_w(l + "input_layernorm.weight");
        if (files_.find(l + "linear_attn.in_proj_qkv.weight")) {
            const std::string a = l + "linear_attn.";
            t.linear = true;
            t.q = upload(files_, a + "in_proj_qkv.weight", true);
            t.z = upload(files_, a + "in_proj_z.weight", true);
            const std::string ba[2] = {a + "in_proj_b.weight", a + "in_proj_a.weight"};
            t.ba = upload_rows(files_, ba);
            t.conv = upload(files_, a + "conv1d.weight", false);
            t.a_log = upload(files_, a + "A_log", false);
            t.dt_bias = upload(files_, a + "dt_bias", false);
            t.q_norm = upload(files_, a + "norm.weight", false);
            t.o = upload(files_, a + "out_proj.weight", true);
        } else {
            t.q = upload(files_, l + "self_attn.q_proj.weight", true);
            t.k = upload(files_, l + "self_attn.k_proj.weight", true);
            t.v = upload(files_, l + "self_attn.v_proj.weight", true);
            t.o = upload(files_, l + "self_attn.o_proj.weight", true);
            t.q_norm = norm_w(l + "self_attn.q_norm.weight");
            t.k_norm = norm_w(l + "self_attn.k_norm.weight");
        }
        t.ffn_norm = norm_w(l + "post_attention_layernorm.weight");
        t.gate = upload(files_, l + "mlp.gate_proj.weight", true);
        t.up = upload(files_, l + "mlp.up_proj.weight", true);
        t.down = upload(files_, l + "mlp.down_proj.weight", true);
        layers_.push_back(std::move(t));
    }
    if (layers_.empty())
        throw std::runtime_error("text encoder: no layers");
    if (opts.layers && layers_.size() < opts.layers)
        throw std::runtime_error(std::format("text encoder: {} layers, {} asked for", layers_.size(), opts.layers));
    if (files_.find(p + "norm.weight"))
        norm_ = norm_w(p + "norm.weight");
    const auto attn = std::ranges::find_if(layers_, [](const Layer& t) { return !t.linear; });
    if (attn == layers_.end())
        throw std::runtime_error("text encoder: no attention layer");
    head_ = uint32_t(attn->q_norm.dims[0]);
    if (head_ != kHeadDim && !(qwen35_ && head_ == 256))
        throw std::runtime_error(std::format("text encoder: {}-wide heads", head_));
    // Qwen3.5's queries carry an output gate per head: [heads][query, gate].
    heads_ = uint32_t(attn->q.dims[1] / (head_ * (qwen35_ ? 2 : 1)));
    kv_ = uint32_t(attn->k.dims[1] / head_);
    rot_ = uint32_t(head_ * rot_share);
    for (const Layer& t : layers_)
        if (t.linear) {
            value_heads_ = uint32_t(t.a_log.dims[0]);
            key_heads_ = uint32_t((t.q.dims[1] - uint64_t(value_heads_) * 128) / 256);
            if (t.q_norm.dims[0] != 128 || t.z.dims[1] != uint64_t(value_heads_) * 128 || !key_heads_ ||
                value_heads_ % key_heads_ || t.conv.dims[0] > 8)
                throw std::runtime_error("text encoder: delta rule heads not 128 wide");
            break;
        }
}

void QwenText::embed(std::span<const int32_t> ids, float* out) const
{
    const uint64_t vocab = embd_.tensor->dims[1], row = uint64_t(E_) * 2;
    std::vector<uint16_t> raw(E_);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0 || uint64_t(ids[i]) >= vocab)
            throw std::runtime_error("token out of range");
        gguf::read_exact(embd_.file->fd(), raw.data(), row, embd_.tensor->offset + uint64_t(ids[i]) * row);
        auto* o = reinterpret_cast<uint32_t*>(out + i * E_);
        for (uint32_t j = 0; j < E_; ++j)
            o[j] = uint32_t(raw[j]) << 16;
    }
}

std::vector<float> QwenText::encode(std::span<const int32_t> ids, uint32_t drop, std::span<const uint32_t> taps,
                                    bool normed, std::span<const Vision> vision)
{
    const uint32_t T = uint32_t(ids.size()), E = E_, kv = kv_ * kHeadDim, qw = heads_ * kHeadDim;
    if (T <= drop)
        throw std::runtime_error("the prompt is all template");
    uint32_t layers = uint32_t(layers_.size());
    if (!taps.empty()) {
        layers = *std::max_element(taps.begin(), taps.end());
        if (layers > layers_.size())
            throw std::runtime_error("text encoder: a tapped layer past its last");
    }
    const uint32_t nt = taps.empty() ? 1 : uint32_t(taps.size());
    const uint32_t q_pad = round_up(T, kAttnRows), k_pad = round_up(T, 128);
    MTL::Buffer* x = scratch("t_x", uint64_t(T) * E * 4);
    MTL::Buffer* xn = scratch("t_xn", uint64_t(T) * E * 4);
    MTL::Buffer* q = scratch("t_q", uint64_t(T) * qw * 4);
    MTL::Buffer* k = scratch("t_k", uint64_t(T) * kv * 4);
    MTL::Buffer* v = scratch("t_v", uint64_t(T) * kv * 4);
    MTL::Buffer* qh = scratch("t_qh", uint64_t(heads_) * q_pad * kHeadDim * 2);
    MTL::Buffer* kh = scratch("t_kh", uint64_t(kv_) * k_pad * kHeadDim * 2);
    MTL::Buffer* vh = scratch("t_vh", uint64_t(kv_) * k_pad * kHeadDim * 2);
    MTL::Buffer* att = scratch("t_att", uint64_t(T) * qw * 4);
    MTL::Buffer* y = scratch("t_y", uint64_t(T) * E * 4);
    const uint32_t pairs = rot_ / 2;
    MTL::Buffer* cs = scratch("t_cs", uint64_t(T) * pairs * 8);
    MTL::Buffer* out = scratch("t_out", uint64_t(T) * nt * E * 4);
    embed(ids, static_cast<float*>(x->contents()));
    // Every token's position on the three rotary axes (time, height, width): a text token's the same on all three,
    // which makes the multi-axis rotation the plain one; an image's tokens take their row and column. With
    // interleaved sections of 24, 20 and 20 pairs, pair i turns by the time axis when i % 3 == 0 or i >= 60, the
    // height axis when i % 3 == 1, the width axis when i % 3 == 2 (Qwen3-VL's M-RoPE; the plain rotation otherwise).
    std::vector<std::array<uint32_t, 3>> pos(T);
    {
        uint32_t cur = 0, t = 0;
        size_t vi = 0;
        while (t < T) {
            if (vi < vision.size() && vision[vi].first == t) {
                const Vision& v = vision[vi++];
                if (t + uint64_t(v.rows) * v.cols > T || v.embeds.size() != uint64_t(v.rows) * v.cols * E)
                    throw std::runtime_error("text encoder: an image's tokens do not fit the sequence");
                if (v.deepstack.size() != kDeepstack)
                    throw std::runtime_error("text encoder: an image needs its three DeepStack features");
                std::memcpy(static_cast<float*>(x->contents()) + uint64_t(t) * E, v.embeds.data(), v.embeds.size() * 4);
                for (uint32_t k = 0; k < v.rows * v.cols; ++k, ++t)
                    pos[t] = {cur, cur + k / v.cols, cur + k % v.cols};
                cur += std::max(v.rows, v.cols);
                continue;
            }
            pos[t++] = {cur, cur, cur};
            ++cur;
        }
        if (vi != vision.size())
            throw std::runtime_error("text encoder: an image starts past the sequence or out of order");
    }
    const bool mrope = !vision.empty() && !qwen35_;
    auto* c = static_cast<float*>(cs->contents());
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t i = 0; i < pairs; ++i) {
            const float inv = 1.0f / std::pow(theta_, float(2 * i) / float(rot_));
            const uint32_t axis = mrope && i < 60 ? i % 3 : 0;
            const float ang = float(pos[t][axis]) * inv;
            c[(uint64_t(t) * pairs + i) * 2] = std::cos(ang);
            c[(uint64_t(t) * pairs + i) * 2 + 1] = std::sin(ang);
        }
    // The DeepStack features, added after the first layers.
    MTL::Buffer* ds = nullptr;
    if (!vision.empty()) {
        uint64_t total = 0;
        for (const Vision& v : vision)
            total += uint64_t(v.rows) * v.cols * E;
        ds = scratch("t_ds", total * kDeepstack * 4);
        auto* d = static_cast<float*>(ds->contents());
        for (uint32_t layer = 0; layer < kDeepstack; ++layer)
            for (const Vision& v : vision) {
                if (v.deepstack[layer].size() != uint64_t(v.rows) * v.cols * E)
                    throw std::runtime_error("text encoder: a DeepStack feature of the wrong size");
                std::memcpy(d, v.deepstack[layer].data(), v.deepstack[layer].size() * 4);
                d += v.deepstack[layer].size();
            }
    }

    MTL::CommandBuffer* cb = ctx_.queue()->commandBuffer();
    cur_cb_ = cb;
    MTL::ComputeCommandEncoder* enc = encoder(cb, 0, -1);
    auto deepstack = [&](uint32_t layer) {
        if (!ds || layer >= kDeepstack)
            return;
        uint64_t off = 0;
        for (uint32_t l = 0; l < layer; ++l)
            for (const Vision& v : vision)
                off += uint64_t(v.rows) * v.cols * E;
        for (const Vision& v : vision) {
            const uint32_t n = v.rows * v.cols * E;
            dispatch_at(enc, "add", {Arg{x, uint64_t(v.first) * E * 4}, Arg{ds, off * 4}, Arg{x, uint64_t(v.first) * E * 4}},
                        &n, sizeof(n), MTL::Size(n, 1, 1), MTL::Size(256, 1, 1));
            off += n;
        }
    };
    // The first token's outlier channels grow to thousands and cancel in the last layers: activations in bfloat
    // alone leave its final state a few percent off.
    bf16_split_ = true;
    // Hidden state i (0: the embeddings) into its column of the taps' rows.
    auto tap = [&](uint32_t i) {
        for (uint32_t j = 0; j < taps.size(); ++j)
            if (taps[j] == i) {
                const uint32_t a[2] = {E, nt * E};
                enc->setComputePipelineState(pso("copy_rows"));
                enc->setBuffer(x, 0, 0);
                enc->setBuffer(out, uint64_t(j) * E * 4, 1);
                enc->setBytes(a, sizeof(a), 2);
                enc->dispatchThreads(MTL::Size(E, T, 1), MTL::Size(256, 1, 1));
                after(enc, "copy_rows");
            }
    };
    tap(0);
    for (uint32_t il = 0; il < layers; ++il) {
        const Layer& L = layers_[il];
        cur_layer_ = il;
        norm(enc, x, &L.attn_norm, xn, T, E, E, eps_);
        if (qwen35_) {
            if (L.linear)
                linear_layer(enc, L, xn, y, T);
            else
                gated_attention(enc, L, xn, y, T, cs);
            add(enc, x, y, x, T * E);
            norm(enc, x, &L.ffn_norm, xn, T, E, E, eps_);
            ffn_dense(enc, L.gate, L.up, L.down, xn, y, 0.0f, T);
            add(enc, x, y, x, T * E);
            deepstack(il);
            tap(il + 1);
            continue;
        }
        proj(enc, L.q, xn, 0, q, 0, T);
        proj(enc, L.k, xn, 0, k, 0, T);
        proj(enc, L.v, xn, 0, v, 0, T);
        norm(enc, q, &L.q_norm, q, T * heads_, kHeadDim, kHeadDim, eps_);
        norm(enc, k, &L.k_norm, k, T * kv_, kHeadDim, kHeadDim, eps_);
        heads(enc, q, qw, 0, heads_, T, q_pad, cs, 1, qh);
        heads(enc, k, kv, 0, kv_, T, k_pad, cs, 1, kh);
        heads(enc, v, kv, 0, kv_, T, k_pad, nullptr, 0, vh);
        attention(enc, qh, kh, vh, att, T, q_pad, T, k_pad, heads_, kv_, 0, UINT32_MAX);
        proj(enc, L.o, att, 0, y, 0, T);
        add(enc, x, y, x, T * E);
        norm(enc, x, &L.ffn_norm, xn, T, E, E, eps_);
        ffn_dense(enc, L.gate, L.up, L.down, xn, y, 0.0f, T);
        add(enc, x, y, x, T * E);
        deepstack(il);
        tap(il + 1);
    }
    if (normed) {
        if (!norm_.buf)
            throw std::runtime_error("text encoder: no final norm");
        norm(enc, x, &norm_, x, T, E, E, eps_);
    }
    bf16_split_ = false;
    enc->endEncoding();
    finish(cb);
    const auto* src = static_cast<const float*>((taps.empty() ? x : out)->contents());
    return std::vector<float>(src + uint64_t(drop) * nt * E, src + uint64_t(T) * nt * E);
}

void QwenText::linear_layer(MTL::ComputeCommandEncoder*& enc, const Layer& L, MTL::Buffer* xn, MTL::Buffer* y,
                            uint32_t T)
{
    const uint32_t KH = key_heads_, VH = value_heads_, width = (2 * KH + VH) * 128, vw = VH * 128;
    MTL::Buffer* m = scratch("g_m", uint64_t(T) * width * 4);
    MTL::Buffer* mc = scratch("g_mc", uint64_t(T) * width * 4);
    MTL::Buffer* z = scratch("g_z", uint64_t(T) * vw * 4);
    MTL::Buffer* ba = scratch("g_ba", uint64_t(T) * 2 * VH * 4);
    MTL::Buffer* q = scratch("g_q", uint64_t(T) * vw * 4);
    MTL::Buffer* k = scratch("g_k", uint64_t(T) * vw * 4);
    MTL::Buffer* v = scratch("g_v", uint64_t(T) * vw * 4);
    MTL::Buffer* g = scratch("g_g", uint64_t(T) * vw * 4);
    MTL::Buffer* beta = scratch("g_beta", uint64_t(T) * VH * 4);
    MTL::Buffer* o = scratch("g_o", uint64_t(T) * vw * 4);
    // Each layer's own state, zeroed now: the GPU runs the layers after all are encoded.
    MTL::Buffer* state = scratch(std::format("g_state{}", cur_layer_), uint64_t(VH) * 128 * 128 * 4);
    std::memset(state->contents(), 0, state->length());
    proj(enc, L.q, xn, 0, m, 0, T);
    proj(enc, L.z, xn, 0, z, 0, T);
    proj(enc, L.ba, xn, 0, ba, 0, T);
    const GdnConvArgs ca{width, uint32_t(L.conv.dims[0]), T};
    enc->setComputePipelineState(pso("gdn_conv"));
    enc->setBuffer(m, 0, 0);
    enc->setBuffer(L.conv.buf, L.conv.off, 1);
    enc->setBuffer(mc, 0, 2);
    enc->setBytes(&ca, sizeof(ca), 3);
    enc->dispatchThreads(MTL::Size(width, 1, 1), MTL::Size(256, 1, 1));
    after(enc, "gdn_conv");
    const GdnPrepArgs pa{KH, VH, width, 1e-6f};
    enc->setComputePipelineState(pso("gdn_prep"));
    enc->setBuffer(mc, 0, 0);
    enc->setBuffer(ba, 0, 1);
    enc->setBuffer(L.a_log.buf, L.a_log.off, 2);
    enc->setBuffer(L.dt_bias.buf, L.dt_bias.off, 3);
    for (uint32_t i = 0; i < 5; ++i)
        enc->setBuffer(std::array{q, k, v, g, beta}[i], 0, 4 + i);
    enc->setBytes(&pa, sizeof(pa), 9);
    enc->dispatchThreadgroups(MTL::Size(VH, T, 1), MTL::Size(128, 1, 1));
    after(enc, "gdn_prep");
    // The delta rule with a decay per head: the per-channel scan with each head's decay on all of its channels.
    const ScanArgs sa{128, T, vw, vw, VH, 0};
    enc->setComputePipelineState(pso("kda_scan"));
    for (uint32_t i = 0; i < 7; ++i)
        enc->setBuffer(std::array{q, k, v, g, beta, state, o}[i], 0, i);
    enc->setBytes(&sa, sizeof(sa), 7);
    enc->setBuffer(state, 0, 8);
    enc->dispatchThreadgroups(MTL::Size(VH, 4, 1), MTL::Size(128, 1, 1));
    after(enc, "kda_scan");
    const GatedRmsArgs ga{VH, eps_};
    enc->setComputePipelineState(pso("gated_rms"));
    enc->setBuffer(o, 0, 0);
    enc->setBuffer(z, 0, 1);
    enc->setBuffer(L.q_norm.buf, L.q_norm.off, 2);
    enc->setBytes(&ga, sizeof(ga), 3);
    enc->dispatchThreadgroups(MTL::Size(VH, T, 1), MTL::Size(128, 1, 1));
    after(enc, "gated_rms");
    proj(enc, L.o, o, 0, y, 0, T);
}

void QwenText::gated_attention(MTL::ComputeCommandEncoder*& enc, const Layer& L, MTL::Buffer* xn, MTL::Buffer* y,
                               uint32_t T, MTL::Buffer* cs)
{
    const uint32_t D = head_, H = heads_, KV = kv_, qw = 2 * H * D, kw = KV * D;
    const uint32_t q_pad = round_up(T, kAttnRows), k_pad = round_up(T, 128);
    MTL::Buffer* q = scratch("a_q", uint64_t(T) * qw * 4);
    MTL::Buffer* k = scratch("a_k", uint64_t(T) * kw * 4);
    MTL::Buffer* v = scratch("a_v", uint64_t(T) * kw * 4);
    MTL::Buffer* qh = scratch("a_qh", uint64_t(H) * q_pad * D * 2);
    MTL::Buffer* kh = scratch("a_kh", uint64_t(KV) * k_pad * D * 2);
    MTL::Buffer* vh = scratch("a_vh", uint64_t(KV) * k_pad * D * 2);
    MTL::Buffer* att = scratch("a_att", uint64_t(T) * H * D * 4);
    std::memset(qh->contents(), 0, qh->length());
    std::memset(kh->contents(), 0, kh->length());
    std::memset(vh->contents(), 0, vh->length());
    proj(enc, L.q, xn, 0, q, 0, T);
    proj(enc, L.k, xn, 0, k, 0, T);
    proj(enc, L.v, xn, 0, v, 0, T);
    heads_partial(enc, q, qw, 0, 2 * D, D, rot_, H, T, q_pad, cs, &L.q_norm, eps_, qh);
    heads_partial(enc, k, kw, 0, D, D, rot_, KV, T, k_pad, cs, &L.k_norm, eps_, kh);
    heads_partial(enc, v, kw, 0, D, D, 0, KV, T, k_pad, cs, nullptr, 0.0f, vh);
    attention(enc, qh, kh, vh, att, T, q_pad, T, k_pad, H, KV, 0, UINT32_MAX, D);
    const GateHeadsArgs ga{H, D, qw, D, 2 * D};
    dispatch(enc, "gate_heads", {att, q}, &ga, sizeof(ga), MTL::Size(D, H, T), MTL::Size(64, 1, 1));
    proj(enc, L.o, att, 0, y, 0, T);
}

void QwenText::load_head(const std::string& path)
{
    const safetensors::Files f = open_files(path);
    lm_head_ = upload(f, "lm_head.weight", true);
    if (lm_head_.dims.size() != 2 || lm_head_.dims[0] != E_)
        throw std::runtime_error(std::format("{}: lm_head.weight is not {} wide", path, E_));
}

uint32_t QwenText::load_adapter(const std::string& dir)
{
    if (qwen35_)
        throw std::runtime_error("text encoder: generation is Qwen3-VL's alone");
    const auto cfg = read_json_file(dir + "/adapter_config.json");
    for (const char* k : {"use_dora", "use_rslora", "fan_in_fan_out", "lora_bias"})
        if (cfg.contains(k) && cfg[k].is_boolean() && cfg[k].get_boolean())
            throw std::runtime_error(std::format("{}: the adapter uses {}", dir, k));
    for (const char* k : {"rank_pattern", "alpha_pattern"})
        if (cfg.contains(k) && cfg[k].is_object() && !cfg[k].get_object().empty())
            throw std::runtime_error(std::format("{}: the adapter uses {}", dir, k));
    if (!cfg.contains("r") || !cfg["r"].is_number() || !cfg.contains("lora_alpha") || !cfg["lora_alpha"].is_number())
        throw std::runtime_error(dir + ": adapter_config.json has no r or lora_alpha");
    const double scale = cfg["lora_alpha"].get_number() / cfg["r"].get_number();
    auto file = safetensors::File::open(dir + "/adapter_model.safetensors");
    if (!file)
        throw std::runtime_error(file.error());
    static constexpr std::pair<const char*, int> kModules[] = {
        {"self_attn.q_proj", kSideQ}, {"self_attn.k_proj", kSideK},  {"self_attn.v_proj", kSideV},
        {"self_attn.o_proj", kSideO}, {"mlp.gate_proj", kSideGate}, {"mlp.up_proj", kSideUp},
        {"mlp.down_proj", kSideDown}};
    // Each module's A [rank][k] and B [rows][rank].
    std::map<std::pair<uint32_t, int>, std::array<const gguf::Tensor*, 2>> pairs;
    for (const auto& t : file->tensors()) {
        std::string_view n = t.name;
        for (const char* p : {"base_model.model.model.", "base_model.model."})
            if (n.starts_with(p)) {
                n.remove_prefix(std::strlen(p));
                break;
            }
        if (n.starts_with("visual."))
            continue;
        int part = -1;
        for (const auto& [suffix, i] : {std::pair{".lora_A.weight", 0}, std::pair{".lora_B.weight", 1}})
            if (n.ends_with(suffix)) {
                n.remove_suffix(std::strlen(suffix));
                part = i;
            }
        unsigned layer = 0;
        int used = 0;
        const std::string m(n);
        int which = -1;
        if (part >= 0 && std::sscanf(m.c_str(), "language_model.layers.%u.%n", &layer, &used) == 1 && used > 0)
            for (const auto& [name, w] : kModules)
                if (std::string_view(m).substr(size_t(used)) == name)
                    which = w;
        if (which < 0 || layer >= layers_.size())
            throw std::runtime_error(std::format("{}: the adapter's {} adapts nothing here", dir, t.name));
        pairs[{layer, which}][part] = &t;
    }
    side_.assign(layers_.size(), {});
    // Rounded to nearest even.
    auto bf16 = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
    };
    // A layer's downs one after another in module order, so q | k | v and gate | up are each one matrix too.
    std::vector<uint64_t> layer_bytes(layers_.size());
    auto base = [&](uint32_t il, int which) -> const Tensor& {
        const Layer& L = layers_[il];
        return which == kSideQ ? L.q : which == kSideK ? L.k : which == kSideV ? L.v : which == kSideO ? L.o
               : which == kSideGate ? L.gate : which == kSideUp ? L.up : L.down;
    };
    for (const auto& [at, p] : pairs) {
        if (!p[0] || !p[1])
            throw std::runtime_error(std::format("{}: layer {} has half an adapter", dir, at.first));
        layer_bytes[at.first] += uint64_t(round_up(uint32_t(p[0]->dims[1]), 64)) * base(at.first, at.second).dims[0] * 2;
    }
    std::vector<Tensor> downs(layers_.size());
    for (uint32_t il = 0; il < layers_.size(); ++il)
        if (layer_bytes[il])
            downs[il] = reserve(layer_bytes[il], gguf::Type::BF16, {layer_bytes[il] / 2});
    std::fill(layer_bytes.begin(), layer_bytes.end(), 0);
    for (const auto& [at, p] : pairs) {
        const Tensor& W = base(at.first, at.second);
        const uint32_t k = uint32_t(W.dims[0]), n = uint32_t(W.dims[1]);
        const uint32_t rank = uint32_t(p[0]->dims[1]), R = round_up(rank, 64);
        if (p[0]->dims[0] != k || p[1]->dims[0] != rank || p[1]->dims[1] != n)
            throw std::runtime_error(std::format("{}: layer {}'s adapter does not fit its matrix", dir, at.first));
        const auto a = read_floats(*file, *p[0]), b = read_floats(*file, *p[1]);
        Side& s = side_[at.first][at.second];
        const Tensor& D = downs[at.first];
        s.down = Tensor{D.buf, D.off + layer_bytes[at.first], gguf::Type::BF16, {k, R}};
        layer_bytes[at.first] += uint64_t(R) * k * 2;
        s.up = reserve(uint64_t(n) * R * 2, gguf::Type::BF16, {R, n});
        auto* d = reinterpret_cast<uint16_t*>(static_cast<char*>(s.down.buf->contents()) + s.down.off);
        auto* u = reinterpret_cast<uint16_t*>(static_cast<char*>(s.up.buf->contents()) + s.up.off);
        std::memset(d, 0, uint64_t(R) * k * 2);
        std::memset(u, 0, uint64_t(n) * R * 2);
        for (uint64_t i = 0; i < uint64_t(rank) * k; ++i)
            d[i] = bf16(a[i]);
        for (uint32_t r = 0; r < n; ++r)
            for (uint32_t j = 0; j < rank; ++j)
                u[uint64_t(r) * R + j] = bf16(float(scale * b[uint64_t(r) * rank + j]));
    }
    // The stacked groups, where every module of one is adapted.
    side_qkv_.assign(layers_.size(), {});
    side_gu_.assign(layers_.size(), {});
    auto stack = [&](uint32_t il, int first, int last) {
        Tensor t = side_[il][first].down;
        for (int w = first; w <= last; ++w)
            if (!side_[il][w].down.buf)
                return Tensor{};
        for (int w = first + 1; w <= last; ++w)
            t.dims[1] += side_[il][w].down.dims[1];
        return t;
    };
    side_rows_ = 0;
    for (uint32_t il = 0; il < layers_.size(); ++il) {
        side_qkv_[il] = stack(il, kSideQ, kSideV);
        side_gu_[il] = stack(il, kSideGate, kSideUp);
        uint64_t all = 0;
        for (const Side& sd : side_[il])
            all += sd.down.buf ? sd.down.dims[1] : 0;
        side_rows_ = std::max(side_rows_, uint32_t(all));
    }
    return uint32_t(pairs.size());
}

std::vector<int32_t> QwenText::generate(std::span<const int32_t> prompt, uint32_t max_new, const Next& next,
                                        bool adapter, uint32_t draft)
{
    if (qwen35_)
        throw std::runtime_error("text encoder: generation is Qwen3-VL's alone");
    if (!lm_head_.buf || !norm_.buf)
        throw std::runtime_error("text encoder: no head or final norm to generate with");
    if (adapter && side_.empty())
        throw std::runtime_error("text encoder: no adapter loaded");
    if (prompt.empty())
        throw std::runtime_error("text encoder: nothing to continue");
    draft = std::min(draft, kMaxDraft);
    const uint32_t cap = round_up(uint32_t(prompt.size()) + max_new + draft + 1, 128);
    cache_k_.clear();
    cache_v_.clear();
    for (uint32_t il = 0; il < layers_.size(); ++il) {
        cache_k_.push_back(scratch(std::format("g_k{}", il), uint64_t(kv_) * cap * kHeadDim * 2));
        cache_v_.push_back(scratch(std::format("g_v{}", il), uint64_t(kv_) * cap * kHeadDim * 2));
        std::memset(cache_k_.back()->contents(), 0, cache_k_.back()->length());
        std::memset(cache_v_.back()->contents(), 0, cache_v_.back()->length());
    }
    struct Done {
        QwenText& t;
        ~Done()
        {
            t.side_on_ = false;
            for (uint32_t il = 0; il < t.cache_k_.size(); ++il) {
                t.drop_scratch(std::format("g_k{}", il));
                t.drop_scratch(std::format("g_v{}", il));
            }
            t.cache_k_.clear();
            t.cache_v_.clear();
        }
    } done{*this};
    side_on_ = adapter;
    const uint32_t V = uint32_t(lm_head_.dims[1]);
    std::vector<float> logits(uint64_t(V) * (kMaxDraft + 1));
    pass(prompt, 0, cap, std::span(logits).first(V), 1);
    // The sequence so far: the prompt, the tokens picked, and last the one not yet run through the model.
    std::vector<int32_t> seq(prompt.begin(), prompt.end());
    std::vector<int32_t> ids;
    int32_t t = next(std::span(logits).first(V), -1);
    if (t < 0 || max_new == 0)
        return {};
    seq.push_back(t);
    uint64_t picked = 1;
    while (picked < max_new) {
        const uint32_t pos = uint32_t(seq.size() - 1);
        ids.assign(1, t);
        // Drafts: what followed the latest earlier occurrence of the last 3, 2 or 1 tokens.
        const uint32_t m = std::min<uint64_t>(draft, max_new - picked);
        for (uint32_t ng = 3; m && ng >= 1 && ids.size() == 1; --ng) {
            if (seq.size() <= ng)
                continue;
            const int32_t* tail = seq.data() + seq.size() - ng;
            for (uint64_t j = seq.size() - ng; j-- > 0;)
                if (std::equal(tail, tail + ng, seq.data() + j)) {
                    for (uint64_t i = j + ng; i < seq.size() && ids.size() <= m; ++i)
                        ids.push_back(seq[i]);
                    if (ids.size() == 1)
                        continue;
                    break;
                }
        }
        const uint32_t T = uint32_t(ids.size());
        pass(ids, pos, cap, std::span(logits).first(uint64_t(V) * T), T);
        // Row i's logits follow ids[i]: they check draft ids[i + 1], or pick past the last.
        bool stop = false;
        for (uint32_t i = 0; i < T && picked < max_new; ++i) {
            const int32_t d = i + 1 < T ? ids[i + 1] : -1;
            t = next(std::span(logits).subspan(uint64_t(V) * i, V), d);
            if (t < 0) {
                stop = true;
                break;
            }
            seq.push_back(t);
            ++picked;
            if (t != d)
                break;
        }
        if (stop)
            break;
        drafted_ += T - 1;
        ++verify_passes_;
    }
    return std::vector<int32_t>(seq.begin() + prompt.size(), seq.end());
}

void QwenText::pass(std::span<const int32_t> ids, uint32_t pos0, uint32_t cap, std::span<float> logits, uint32_t rows)
{
    const uint32_t T = uint32_t(ids.size()), E = E_, kv = kv_ * kHeadDim, qw = heads_ * kHeadDim;
    const uint32_t nff = uint32_t(layers_[0].gate.dims[1]), q_pad = round_up(T, kAttnRows), pairs = kHeadDim / 2;
    if (pos0 + T > cap)
        throw std::runtime_error("text encoder: past the cache");
    MTL::Buffer* x = scratch("g_x", uint64_t(T) * E * 4);
    MTL::Buffer* xn = scratch("g_xn", uint64_t(T) * E * 4);
    MTL::Buffer* q = scratch("g_q", uint64_t(T) * qw * 4);
    MTL::Buffer* k = scratch("g_kr", uint64_t(T) * kv * 4);
    MTL::Buffer* v = scratch("g_vr", uint64_t(T) * kv * 4);
    MTL::Buffer* qh = scratch("g_qh", uint64_t(heads_) * q_pad * kHeadDim * 2);
    MTL::Buffer* att = scratch("g_att", uint64_t(T) * qw * 4);
    MTL::Buffer* y = scratch("g_y", uint64_t(T) * E * 4);
    MTL::Buffer* gu = scratch("g_gu", uint64_t(T) * nff * 8);
    MTL::Buffer* m = scratch("g_m", uint64_t(T) * nff * 4);
    MTL::Buffer* cs = scratch("g_cs", uint64_t(T) * pairs * 8);
    MTL::Buffer* out = scratch("g_logits", logits.size() * 4);
    embed(ids, static_cast<float*>(x->contents()));
    auto* c = static_cast<float*>(cs->contents());
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t i = 0; i < pairs; ++i) {
            const float inv = 1.0f / std::pow(theta_, float(2 * i) / float(kHeadDim));
            const float ang = float(pos0 + t) * inv;
            c[(uint64_t(t) * pairs + i) * 2] = std::cos(ang);
            c[(uint64_t(t) * pairs + i) * 2 + 1] = std::sin(ang);
        }

    MTL::CommandBuffer* cb = ctx_.queue()->commandBuffer();
    cur_cb_ = cb;
    MTL::ComputeCommandEncoder* enc = encoder(cb, 0, -1);
    // A projection's adapter, added to its output (n wide).
    auto side = [&](uint32_t il, int which, MTL::Buffer* in, Arg o, uint32_t n) {
        if (!side_on_ || !side_[il][which].down.buf)
            return;
        const Side& s = side_[il][which];
        const uint32_t R = uint32_t(s.down.dims[1]);
        MTL::Buffer* lo = scratch("g_side_lo", uint64_t(T) * R * 4);
        MTL::Buffer* sy = scratch("g_side_y", uint64_t(T) * n * 4);
        proj(enc, s.down, in, 0, lo, 0, T);
        proj(enc, s.up, lo, 0, sy, 0, T);
        const uint32_t aa[2] = {n, n};
        dispatch_at(enc, "add_rows", {o, Arg{sy}}, aa, sizeof(aa), MTL::Size(n, T, 1), MTL::Size(256, 1, 1));
    };
    // Heads of T rows into a cache from row pos0 (rope: rotated by cs).
    auto cache = [&](MTL::Buffer* src, bool rope, MTL::Buffer* dst) {
        const HeadsArgs a{T, kv, 0, kHeadDim, cap, pos0, rope ? 1u : 0u};
        dispatch(enc, "heads_half", {src, rope ? cs : src, dst}, &a, sizeof(a), MTL::Size(kHeadDim / 2, T, kv_),
                 MTL::Size(64, 1, 1));
    };
    // A few tokens (decode, a draft's check): the GEMVs reading the same input share a dispatch, the adapter's
    // stacked downs with them; its ups, the output projections and the FFN's down add straight into their outputs
    // and the residual.
    const bool few = T < gemm_min_tokens_;
    MTL::Buffer* lo = few && side_on_ ? scratch("g_side_lo", uint64_t(T) * side_rows_ * 4) : nullptr;
    // Matrices with x, the adapter's downs (into lo) beside them; then its ups added into each output.
    auto few_proj = [&](uint32_t il, std::initializer_list<std::tuple<const Tensor*, int, Arg, bool>> mats,
                        MTL::Buffer* in, const Tensor* stacked) {
        std::vector<Dense> jobs, ups;
        for (const auto& [w, which, o, acc] : mats)
            jobs.push_back({w, in, 0, o.buf, o.off, 0, acc});
        if (side_on_) {
            const Tensor* down = stacked && stacked->buf ? stacked
                                 : mats.size() == 1 ? &side_[il][std::get<1>(*mats.begin())].down
                                                    : nullptr;
            if (down && down->buf) {
                jobs.push_back({down, in, 0, lo, 0});
                uint32_t col = 0;
                for (const auto& [w, which, o, acc] : mats) {
                    ups.push_back({&side_[il][which].up, lo, uint64_t(col) * 4, o.buf, o.off, 0, true,
                                   uint32_t(down->dims[1])});
                    col += uint32_t(side_[il][which].down.dims[1]);
                }
            }
        }
        gemv_dense(enc, jobs, T);
        if (!ups.empty())
            gemv_dense(enc, ups, T);
        else
            for (const auto& [w, which, o, acc] : mats)
                side(il, which, in, o, uint32_t(w->dims[1]));
    };
    // As encode(): a prompt's first token's outlier channels need more than bfloat activations; a few tokens' GEMVs
    // take x in float, so a token's logits are the same whatever else a pass runs.
    bf16_split_ = true;
    for (uint32_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        cur_layer_ = il;
        norm(enc, x, &L.attn_norm, xn, T, E, E, eps_);
        if (few) {
            few_proj(il, {{&L.q, kSideQ, Arg{q}, false}, {&L.k, kSideK, Arg{k}, false}, {&L.v, kSideV, Arg{v}, false}},
                     xn, &side_qkv_[il]);
        } else {
            proj(enc, L.q, xn, 0, q, 0, T);
            side(il, kSideQ, xn, Arg{q}, qw);
            proj(enc, L.k, xn, 0, k, 0, T);
            side(il, kSideK, xn, Arg{k}, kv);
            proj(enc, L.v, xn, 0, v, 0, T);
            side(il, kSideV, xn, Arg{v}, kv);
        }
        norm(enc, q, &L.q_norm, q, T * heads_, kHeadDim, kHeadDim, eps_);
        norm(enc, k, &L.k_norm, k, T * kv_, kHeadDim, kHeadDim, eps_);
        heads(enc, q, qw, 0, heads_, T, q_pad, cs, 1, qh);
        cache(k, true, cache_k_[il]);
        cache(v, false, cache_v_[il]);
        if (T <= 4)
            attention_decode(enc, qh, cache_k_[il], cache_v_[il], att, T, q_pad, pos0 + T, cap, heads_, kv_, pos0);
        else
            attention(enc, qh, cache_k_[il], cache_v_[il], att, T, q_pad, pos0 + T, cap, heads_, kv_, pos0,
                      UINT32_MAX);
        const uint64_t up_off = uint64_t(T) * nff * 4; // the up half of gu
        const SwigluArgs sa{T * nff, 0.0f};
        if (few) {
            few_proj(il, {{&L.o, kSideO, Arg{x}, true}}, att, nullptr);
            norm(enc, x, &L.ffn_norm, xn, T, E, E, eps_);
            few_proj(il, {{&L.gate, kSideGate, Arg{gu}, false}, {&L.up, kSideUp, Arg{gu, up_off}, false}}, xn,
                     &side_gu_[il]);
            dispatch_at(enc, "swiglu", {Arg{gu}, Arg{gu, up_off}, Arg{m}}, &sa, sizeof(sa), MTL::Size(T * nff, 1, 1),
                        MTL::Size(256, 1, 1));
            few_proj(il, {{&L.down, kSideDown, Arg{x}, true}}, m, nullptr);
            continue;
        }
        proj(enc, L.o, att, 0, y, 0, T);
        side(il, kSideO, att, Arg{y}, E);
        add(enc, x, y, x, T * E);
        norm(enc, x, &L.ffn_norm, xn, T, E, E, eps_);
        if (side_on_) {
            proj(enc, L.gate, xn, 0, gu, 0, T);
            side(il, kSideGate, xn, Arg{gu}, nff);
            proj(enc, L.up, xn, 0, gu, up_off, T);
            side(il, kSideUp, xn, Arg{gu, up_off}, nff);
            dispatch_at(enc, "swiglu", {Arg{gu}, Arg{gu, up_off}, Arg{m}}, &sa, sizeof(sa), MTL::Size(T * nff, 1, 1),
                        MTL::Size(256, 1, 1));
            proj(enc, L.down, m, 0, y, 0, T);
            side(il, kSideDown, m, Arg{y}, E);
        } else {
            ffn_dense(enc, L.gate, L.up, L.down, xn, y, 0.0f, T);
        }
        add(enc, x, y, x, T * E);
    }
    norm(enc, x, &norm_, xn, rows, E, E, eps_, uint64_t(T - rows) * E * 4, 0);
    proj(enc, lm_head_, xn, 0, out, 0, rows);
    bf16_split_ = false;
    enc->endEncoding();
    finish(cb);
    std::memcpy(logits.data(), out->contents(), logits.size() * 4);
}

} // namespace mako::models
