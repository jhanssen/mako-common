// The decode kernels against CPU references: gemv_dense (BF16 rows, 1 to 6 tokens, up to 4 jobs a dispatch, added
// into y, strided x and y, x in float or rounded to bfloat; each token's sums bit for bit those of the token alone) and attention_decode (1 to 4
// causal queries over 1 to 3000 keys, grouped heads), the latter also against the flash attention kernel.
//   decode_test
#include "models/runtime.hpp"
#include "mtl/context.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <print>
#include <random>
#include <vector>

namespace {

class Harness final : public mako::models::TransformerRuntime {
public:
    Harness(mako::mtl::Context& ctx) : TransformerRuntime(ctx, mako::gpu::Telemetry::off) {}
    const char* name() const override { return "decode test"; }
    using TransformerRuntime::attention;
    using TransformerRuntime::attention_decode;
    using TransformerRuntime::ctx_;
    using TransformerRuntime::cur_cb_;
    using TransformerRuntime::Dense;
    using TransformerRuntime::encoder;
    using TransformerRuntime::finish;
    using TransformerRuntime::gemv_dense;
    using TransformerRuntime::scratch;
    using TransformerRuntime::Tensor;

    template <typename F>
    void run(F&& f)
    {
        MTL::CommandBuffer* cb = ctx_.queue()->commandBuffer();
        cur_cb_ = cb;
        MTL::ComputeCommandEncoder* enc = encoder(cb, 0, -1);
        f(enc);
        enc->endEncoding();
        finish(cb);
    }
};

int failures = 0;
void check(bool ok, const std::string& what)
{
    std::println("  {}  {}", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}

uint16_t to_bf16(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
float from_bf16(uint16_t h)
{
    const uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::mt19937 rng(11);
std::normal_distribution<float> nd;

void gemv_cases(Harness& h)
{
    struct Job {
        uint32_t k, n, ldx, ldy;
        bool acc, bf16_x = false;
    };
    // One dispatch's jobs; ldx / ldy 0: packed.
    const std::vector<std::vector<Job>> cases = {
        {{4096, 1000, 0, 0, false}},
        {{12288, 64, 0, 0, true}},
        {{8, 5, 0, 0, false}},
        {{4096, 4096, 0, 0, false}, {4096, 1024, 0, 0, false}, {4096, 1024, 0, 0, false}, {4096, 384, 0, 0, false}},
        {{128, 3001, 384, 0, true}, {128, 1024, 384, 1030, true}, {256, 77, 384, 0, false}},
        {{4096, 1000, 0, 0, false, true}, {4096, 64, 0, 0, true, false}},
    };
    int ci = 0;
    for (const auto& jobs : cases) {
        for (uint32_t T : {1u, 2u, 3u, 4u, 6u}) {
            struct Data {
                std::vector<uint16_t> w;
                std::vector<float> x, y0;
                MTL::Buffer *wb, *xb, *yb;
            };
            std::vector<Data> d(jobs.size());
            std::vector<Harness::Tensor> ws(jobs.size());
            std::vector<Harness::Dense> dense;
            for (size_t j = 0; j < jobs.size(); ++j) {
                const Job& J = jobs[j];
                const uint32_t ldx = J.ldx ? J.ldx : J.k, ldy = J.ldy ? J.ldy : J.n;
                d[j].w.resize(uint64_t(J.k) * J.n);
                for (auto& v : d[j].w)
                    v = to_bf16(nd(rng) * 0.05f);
                d[j].x.resize(uint64_t(T) * ldx);
                for (auto& v : d[j].x)
                    v = nd(rng);
                d[j].y0.resize(uint64_t(T) * ldy);
                for (auto& v : d[j].y0)
                    v = nd(rng);
                d[j].wb = h.scratch(std::format("w{}", j), d[j].w.size() * 2);
                d[j].xb = h.scratch(std::format("x{}", j), d[j].x.size() * 4);
                d[j].yb = h.scratch(std::format("y{}", j), d[j].y0.size() * 4 + 64);
                std::memcpy(d[j].wb->contents(), d[j].w.data(), d[j].w.size() * 2);
                std::memcpy(d[j].xb->contents(), d[j].x.data(), d[j].x.size() * 4);
                ws[j] = Harness::Tensor{d[j].wb, 0, mako::gguf::Type::BF16, {J.k, J.n}};
            }
            for (size_t j = 0; j < jobs.size(); ++j)
                dense.push_back({&ws[j], d[j].xb, 0, d[j].yb, 0, jobs[j].ldy, jobs[j].acc, jobs[j].ldx, jobs[j].bf16_x});
            auto run = [&](uint32_t t0, uint32_t nt) {
                for (size_t j = 0; j < jobs.size(); ++j)
                    std::memcpy(d[j].yb->contents(), d[j].y0.data(), d[j].y0.size() * 4);
                std::vector<Harness::Dense> dd = dense;
                for (size_t j = 0; j < jobs.size(); ++j) {
                    const uint32_t ldx = jobs[j].ldx ? jobs[j].ldx : jobs[j].k;
                    const uint32_t ldy = jobs[j].ldy ? jobs[j].ldy : jobs[j].n;
                    dd[j].x_off = uint64_t(t0) * ldx * 4;
                    dd[j].y_off = uint64_t(t0) * ldy * 4;
                }
                h.run([&](MTL::ComputeCommandEncoder*& enc) { h.gemv_dense(enc, dd, nt); });
                std::vector<std::vector<float>> out(jobs.size());
                for (size_t j = 0; j < jobs.size(); ++j)
                    out[j].assign(static_cast<float*>(d[j].yb->contents()),
                                  static_cast<float*>(d[j].yb->contents()) + d[j].y0.size());
                return out;
            };
            const auto all = run(0, T);
            double worst = 0;
            bool untouched = true, same = true;
            for (size_t j = 0; j < jobs.size(); ++j) {
                const Job& J = jobs[j];
                const uint32_t ldx = J.ldx ? J.ldx : J.k, ldy = J.ldy ? J.ldy : J.n;
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t r = 0; r < ldy; ++r) {
                        const float got = all[j][uint64_t(t) * ldy + r], before = d[j].y0[uint64_t(t) * ldy + r];
                        if (r >= J.n) {
                            untouched &= got == before;
                            continue;
                        }
                        double ref = J.acc ? before : 0.0, mag = J.acc ? std::fabs(before) : 0.0;
                        for (uint32_t i = 0; i < J.k; ++i) {
                            const float xi = d[j].x[uint64_t(t) * ldx + i];
                            const double p = double(from_bf16(d[j].w[uint64_t(r) * J.k + i])) *
                                             (J.bf16_x ? from_bf16(to_bf16(xi)) : xi);
                            ref += p;
                            mag += std::fabs(p);
                        }
                        worst = std::max(worst, std::fabs(got - ref) / std::max(mag, 1e-30));
                    }
                }
            }
            // Each token alone gives the same bits.
            for (uint32_t t = 0; t < T; ++t) {
                const auto one = run(t, 1);
                for (size_t j = 0; j < jobs.size(); ++j) {
                    const uint32_t ldy = jobs[j].ldy ? jobs[j].ldy : jobs[j].n;
                    same &= std::memcmp(&one[j][uint64_t(t) * ldy], &all[j][uint64_t(t) * ldy], jobs[j].n * 4) == 0;
                }
            }
            check(worst < 1e-5 && untouched && same,
                  std::format("gemv_dense case {} ({} jobs, first {}x{}), {} tokens: rel error {:.1e}{}{}", ci,
                              jobs.size(), jobs[0].k, jobs[0].n, T, worst, untouched ? "" : ", wrote past n",
                              same ? "" : ", a token differs alone"));
        }
        ++ci;
    }
}

void attention_cases(Harness& h)
{
    constexpr uint32_t D = 128, heads = 32, kv = 8, G = heads / kv;
    for (const uint32_t n_k : {1u, 4u, 63u, 300u, 3000u})
        for (uint32_t n_q = 1; n_q <= std::min(4u, n_k); ++n_q) {
            const uint32_t q_pad = 64, k_pad = (n_k + 127) / 128 * 128, q_pos0 = n_k - n_q;
            std::vector<__fp16> q(uint64_t(heads) * q_pad * D, 0), k(uint64_t(kv) * k_pad * D, 0), v(k.size(), 0);
            for (uint32_t hh = 0; hh < heads; ++hh)
                for (uint32_t t = 0; t < n_q; ++t)
                    for (uint32_t i = 0; i < D; ++i)
                        q[(uint64_t(hh) * q_pad + t) * D + i] = __fp16(nd(rng));
            for (uint32_t g = 0; g < kv; ++g)
                for (uint32_t j = 0; j < n_k; ++j)
                    for (uint32_t i = 0; i < D; ++i) {
                        k[(uint64_t(g) * k_pad + j) * D + i] = __fp16(nd(rng));
                        v[(uint64_t(g) * k_pad + j) * D + i] = __fp16(nd(rng));
                    }
            MTL::Buffer *qb = h.scratch("aq", q.size() * 2), *kb = h.scratch("ak", k.size() * 2),
                        *vb = h.scratch("av", v.size() * 2), *ob = h.scratch("ao", uint64_t(q_pad) * heads * D * 4),
                        *fb = h.scratch("af", uint64_t(q_pad) * heads * D * 4);
            std::memcpy(qb->contents(), q.data(), q.size() * 2);
            std::memcpy(kb->contents(), k.data(), k.size() * 2);
            std::memcpy(vb->contents(), v.data(), v.size() * 2);
            h.run([&](MTL::ComputeCommandEncoder*& enc) {
                h.attention_decode(enc, qb, kb, vb, ob, n_q, q_pad, n_k, k_pad, heads, kv, q_pos0);
                h.attention(enc, qb, kb, vb, fb, n_q, q_pad, n_k, k_pad, heads, kv, q_pos0, UINT32_MAX);
            });
            const auto* o = static_cast<const float*>(ob->contents());
            const auto* f = static_cast<const float*>(fb->contents());
            double worst = 0, flash = 0;
            for (uint32_t t = 0; t < n_q; ++t)
                for (uint32_t hh = 0; hh < heads; ++hh) {
                    const uint32_t g = hh / G, seen = q_pos0 + t + 1;
                    std::vector<double> s(seen);
                    double mx = -1e300;
                    for (uint32_t j = 0; j < seen; ++j) {
                        double a = 0;
                        for (uint32_t i = 0; i < D; ++i)
                            a += double(q[(uint64_t(hh) * q_pad + t) * D + i]) * double(k[(uint64_t(g) * k_pad + j) * D + i]);
                        s[j] = a / std::sqrt(double(D));
                        mx = std::max(mx, s[j]);
                    }
                    double sum = 0;
                    for (auto& e : s)
                        sum += (e = std::exp(e - mx));
                    for (uint32_t i = 0; i < D; ++i) {
                        double ref = 0;
                        for (uint32_t j = 0; j < seen; ++j)
                            ref += s[j] / sum * double(v[(uint64_t(g) * k_pad + j) * D + i]);
                        const uint64_t e = (uint64_t(t) * heads + hh) * D + i;
                        worst = std::max(worst, std::fabs(o[e] - ref));
                        flash = std::max(flash, std::fabs(o[e] - double(f[e])));
                    }
                }
            check(worst < 1e-4 && flash < 5e-3,
                  std::format("attention_decode {} queries over {} keys: max error {:.1e}, {:.1e} from the flash kernel",
                              n_q, n_k, worst, flash));
        }
}

} // namespace

int main()
{
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    mako::mtl::Context ctx;
    Harness h(ctx);
    gemv_cases(h);
    attention_cases(h);
    if (failures)
        std::println("{} failed", failures);
    return failures ? 1 : 0;
}
