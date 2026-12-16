// Quantizers (Q4_K, Q5_K, Q6_K): round-trip error of random rows through CPU dequantization, and the GPU GEMV and
// prefill GEMM on the quantized rows against the CPU product with the dequantized rows (the layouts the kernels read).
// Formats without a quantizer (Q3_K): random blocks, the same GEMV and GEMM checks.
//   quant_test
#include "mtl/context.hpp"
#include "mtl/gemm.hpp"
#include "mtl/gemv.hpp"
#include "quant/dequant.hpp"
#include "quant/quantize.hpp"

#include <cmath>
#include <cstring>
#include <format>
#include <print>
#include <random>
#include <vector>

int main()
{
    using mako::gguf::Type;
    mako::mtl::Context ctx;
    mako::mtl::Gemv gemv(ctx);
    mako::mtl::Gemm gemm(ctx);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd;
    const uint32_t k = 4096, n = 64;
    // Rows with a few large outliers, as weight rows have.
    std::vector<float> w(uint64_t(k) * n), x(k);
    for (auto& v : w)
        v = nd(rng) * 0.02f * (rng() % 64 == 0 ? 8.0f : 1.0f);
    for (auto& v : x)
        v = nd(rng);
    int failures = 0;
    auto check = [&](bool ok, const std::string& what) {
        std::println("  {}  {}", ok ? "ok  " : "FAIL", what);
        failures += !ok;
    };
    // Expected relative RMS error at these bit widths (Gaussian rows): generous upper bounds.
    const struct {
        Type type;
        double limit;
    } cases[] = {{Type::Q4_K, 0.12}, {Type::Q5_K, 0.06}, {Type::Q6_K, 0.03}};
    for (const auto& c : cases) {
        const uint64_t rb = mako::mtl::Gemv::row_bytes(c.type, k);
        std::vector<std::byte> q(rb * n);
        std::vector<float> back(uint64_t(k) * n);
        for (uint32_t r = 0; r < n; ++r) {
            mako::quant::quantize_row(c.type, w.data() + uint64_t(r) * k, q.data() + r * rb, k);
            mako::quant::dequant_row(c.type, q.data() + r * rb, back.data() + uint64_t(r) * k, k);
        }
        double err = 0, ref = 0;
        for (uint64_t i = 0; i < w.size(); ++i) {
            err += double(back[i] - w[i]) * (back[i] - w[i]);
            ref += double(w[i]) * w[i];
        }
        const double rel = std::sqrt(err / ref);
        check(rel < c.limit, std::format("{}: round trip relative RMS error {:.4f} (limit {})",
                                         mako::gguf::traits(c.type).name, rel, c.limit));

        mako::mtl::Ref<MTL::Buffer> wb(ctx.device()->newBuffer(q.size(), MTL::ResourceStorageModeShared));
        std::memcpy(wb->contents(), q.data(), q.size());
        mako::mtl::Ref<MTL::Buffer> xb(ctx.device()->newBuffer(k * 4, MTL::ResourceStorageModeShared));
        std::memcpy(xb->contents(), x.data(), k * 4);
        mako::mtl::Ref<MTL::Buffer> yb(ctx.device()->newBuffer(n * 4, MTL::ResourceStorageModeShared));
        auto* cb = ctx.queue()->commandBuffer();
        auto* enc = cb->computeCommandEncoder();
        gemv.encode(enc, mako::mtl::Gemv::Args{c.type, k, n, 1, 1, false}, wb.get(), 0, xb.get(), 0, yb.get(), 0);
        enc->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        const auto* y = static_cast<const float*>(yb->contents());
        double gerr = 0, gref = 0;
        for (uint32_t r = 0; r < n; ++r) {
            double dot = 0;
            for (uint32_t i = 0; i < k; ++i)
                dot += double(back[uint64_t(r) * k + i]) * x[i];
            gerr += (y[r] - dot) * (y[r] - dot);
            gref += dot * dot;
        }
        const double grel = std::sqrt(gerr / gref);
        check(grel < 1e-4, std::format("{}: GPU GEMV vs CPU dequantized product, relative error {:.2e}",
                                       mako::gguf::traits(c.type).name, grel));

        // The prefill GEMM (half activations and weights) over T tokens.
        const uint32_t T = 300;
        std::vector<_Float16> xh(uint64_t(T) * k);
        for (auto& v : xh)
            v = _Float16(nd(rng));
        mako::mtl::Ref<MTL::Buffer> xhb(ctx.device()->newBuffer(xh.size() * 2, MTL::ResourceStorageModeShared));
        std::memcpy(xhb->contents(), xh.data(), xh.size() * 2);
        mako::mtl::Ref<MTL::Buffer> ytb(ctx.device()->newBuffer(uint64_t(T) * n * 4, MTL::ResourceStorageModeShared));
        cb = ctx.queue()->commandBuffer();
        enc = cb->computeCommandEncoder();
        gemm.encode(enc, c.type, k, n, T, wb.get(), 0, xhb.get(), 0, ytb.get(), 0);
        enc->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        const auto* yt = static_cast<const float*>(ytb->contents());
        double merr = 0, mref = 0;
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t r = 0; r < n; ++r) {
                double dot = 0;
                for (uint32_t i = 0; i < k; ++i)
                    dot += double(_Float16(back[uint64_t(r) * k + i])) * double(xh[uint64_t(t) * k + i]);
                const double e = yt[uint64_t(t) * n + r] - dot;
                merr += e * e;
                mref += dot * dot;
            }
        const double mrel = std::sqrt(merr / mref);
        check(mrel < 1e-3, std::format("{}: GPU GEMM ({} tokens) vs CPU product with half weights, relative error {:.2e}",
                                       mako::gguf::traits(c.type).name, T, mrel));
    }
    // With an importance per column, the error weighted by it is lower than without.
    {
        std::vector<float> imp(k);
        for (auto& v : imp)
            v = std::exp(2.0f * nd(rng));
        for (const auto t : {Type::Q4_K, Type::Q6_K}) {
            const uint64_t rb = mako::mtl::Gemv::row_bytes(t, k);
            std::vector<std::byte> q(rb);
            std::vector<float> back(k);
            double plain = 0, weighted = 0;
            for (uint32_t r = 0; r < n; ++r) {
                const float* row = w.data() + uint64_t(r) * k;
                for (const bool use : {false, true}) {
                    mako::quant::quantize_row(t, row, q.data(), k, use ? imp.data() : nullptr);
                    mako::quant::dequant_row(t, q.data(), back.data(), k);
                    double e = 0;
                    for (uint32_t i = 0; i < k; ++i)
                        e += imp[i] * double(back[i] - row[i]) * (back[i] - row[i]);
                    (use ? weighted : plain) += e;
                }
            }
            check(weighted < plain, std::format("{}: importance-weighted error {:.3e} with the importance, {:.3e} without",
                                                mako::gguf::traits(t).name, weighted, plain));
        }
    }
    // Random blocks (d small and finite) of formats mako dequantizes but does not quantize.
    for (const auto t : {Type::Q3_K}) {
        const auto& tr = mako::gguf::traits(t);
        const uint64_t rb = mako::mtl::Gemv::row_bytes(t, k), blocks = uint64_t(k) / tr.block_elems * n;
        const uint64_t d_off = t == Type::Q3_K ? 108 : 0;
        std::vector<std::byte> q(rb * n);
        for (auto& b : q)
            b = std::byte(rng());
        for (uint64_t i = 0; i < blocks; ++i) {
            const _Float16 d = _Float16(0.001f * float(1 + i % 7));
            std::memcpy(q.data() + i * tr.block_bytes + d_off, &d, 2);
        }
        std::vector<float> back(uint64_t(k) * n);
        for (uint32_t r = 0; r < n; ++r)
            mako::quant::dequant_row(t, q.data() + r * rb, back.data() + uint64_t(r) * k, k);
        mako::mtl::Ref<MTL::Buffer> wb(ctx.device()->newBuffer(q.size(), MTL::ResourceStorageModeShared));
        std::memcpy(wb->contents(), q.data(), q.size());
        mako::mtl::Ref<MTL::Buffer> xb(ctx.device()->newBuffer(k * 4, MTL::ResourceStorageModeShared));
        std::memcpy(xb->contents(), x.data(), k * 4);
        mako::mtl::Ref<MTL::Buffer> yb(ctx.device()->newBuffer(n * 4, MTL::ResourceStorageModeShared));
        const uint32_t T = 300;
        std::vector<_Float16> xh(uint64_t(T) * k);
        for (auto& v : xh)
            v = _Float16(nd(rng));
        mako::mtl::Ref<MTL::Buffer> xhb(ctx.device()->newBuffer(xh.size() * 2, MTL::ResourceStorageModeShared));
        std::memcpy(xhb->contents(), xh.data(), xh.size() * 2);
        mako::mtl::Ref<MTL::Buffer> ytb(ctx.device()->newBuffer(uint64_t(T) * n * 4, MTL::ResourceStorageModeShared));
        auto* cb = ctx.queue()->commandBuffer();
        auto* enc = cb->computeCommandEncoder();
        gemv.encode(enc, mako::mtl::Gemv::Args{t, k, n, 1, 1, false}, wb.get(), 0, xb.get(), 0, yb.get(), 0);
        gemm.encode(enc, t, k, n, T, wb.get(), 0, xhb.get(), 0, ytb.get(), 0);
        enc->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        const auto* y = static_cast<const float*>(yb->contents());
        double gerr = 0, gref = 0;
        for (uint32_t r = 0; r < n; ++r) {
            double dot = 0;
            for (uint32_t i = 0; i < k; ++i)
                dot += double(back[uint64_t(r) * k + i]) * x[i];
            gerr += (y[r] - dot) * (y[r] - dot);
            gref += dot * dot;
        }
        const double grel = std::sqrt(gerr / gref);
        check(grel < 1e-4, std::format("{}: GPU GEMV vs CPU dequantized product (random blocks), relative error {:.2e}",
                                       tr.name, grel));
        const auto* yt = static_cast<const float*>(ytb->contents());
        double merr = 0, mref = 0;
        for (uint32_t tok = 0; tok < T; ++tok)
            for (uint32_t r = 0; r < n; ++r) {
                double dot = 0;
                for (uint32_t i = 0; i < k; ++i)
                    dot += double(_Float16(back[uint64_t(r) * k + i])) * double(xh[uint64_t(tok) * k + i]);
                const double e = yt[uint64_t(tok) * n + r] - dot;
                merr += e * e;
                mref += dot * dot;
            }
        const double mrel = std::sqrt(merr / mref);
        check(mrel < 1e-3, std::format("{}: GPU GEMM ({} tokens) vs CPU product with half weights, relative error {:.2e}",
                                       tr.name, T, mrel));
    }
    std::println("{}", failures ? std::format("{} FAILED", failures) : "all passed");
    return failures ? 1 : 0;
}
