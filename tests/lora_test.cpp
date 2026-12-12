// add_lora with LoKr modules (LyCORIS) against W + s kron(w1, w2) on the CPU: factors whole or as products (alpha /
// rank then), BF16, F16 and int8 weights, part of a fused matrix with its rows rotated, a CPU matrix, the add's
// scale; rows outside the adapted ones untouched, and a LoKr refused unmerged.
//   lora_test <temporary dir>
#include "models/runtime.hpp"
#include "mtl/context.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <optional>
#include <print>
#include <random>
#include <vector>

namespace {

using mako::gguf::Type;
using Runtime = mako::models::TransformerRuntime;

int failures = 0;
void check(bool ok, const std::string& what)
{
    std::println("  {}  {}", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}

class Harness final : public Runtime {
public:
    Harness(mako::mtl::Context& ctx) : TransformerRuntime(ctx, mako::gpu::Telemetry::off) {}
    const char* name() const override { return "lora test"; }
    bool keeps_loras_unmerged() const override { return true; }
    std::map<std::string, LoraTarget> targets;
    std::map<std::string, std::pair<std::vector<float>*, uint32_t>> cpu; // values, columns
    LoraTarget lora_target(const std::string& m) override
    {
        const auto it = targets.find(m);
        return it == targets.end() ? LoraTarget{} : it->second;
    }
    float* lora_cpu(const std::string& m, uint32_t& rows, uint32_t& cols) override
    {
        const auto it = cpu.find(m);
        if (it == cpu.end())
            return nullptr;
        cols = it->second.second;
        rows = uint32_t(it->second.first->size() / cols);
        return it->second.first->data();
    }
    MTL::Buffer* buffer(uint64_t bytes) { return ctx_.device()->newBuffer(bytes, MTL::ResourceStorageModeShared); }
};

float from_bf16(uint16_t h)
{
    const uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t to_bf16(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// A safetensors file of F32 tensors (shapes as PyTorch gives them: rows first).
struct Writer {
    struct T {
        std::vector<uint64_t> shape;
        std::vector<float> v;
    };
    std::map<std::string, T> ts;
    void write(const std::filesystem::path& p) const
    {
        std::string h = "{\"__metadata__\":{\"format\":\"pt\"}";
        uint64_t off = 0;
        for (const auto& [n, t] : ts) {
            std::string shape;
            for (const auto d : t.shape)
                shape += (shape.empty() ? "" : ",") + std::to_string(d);
            h += std::format(",\"{}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{},{}]}}", n, shape, off,
                             off + t.v.size() * 4);
            off += t.v.size() * 4;
        }
        h += "}";
        while (h.size() % 8)
            h += ' ';
        std::ofstream o(p, std::ios::binary);
        const uint64_t len = h.size();
        o.write(reinterpret_cast<const char*>(&len), 8);
        o.write(h.data(), std::streamsize(h.size()));
        for (const auto& [n, t] : ts)
            o.write(reinterpret_cast<const char*>(t.v.data()), std::streamsize(t.v.size() * 4));
    }
};

std::mt19937 rng(7);
std::vector<float> randn(size_t n, float s)
{
    std::normal_distribution<float> d(0.0f, s);
    std::vector<float> v(n);
    for (auto& x : v)
        x = d(rng);
    return v;
}

std::vector<float> matmul(const std::vector<float>& a, const std::vector<float>& b, uint32_t n, uint32_t r, uint32_t m)
{
    std::vector<float> o(size_t(n) * m);
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = 0; j < m; ++j) {
            double s = 0;
            for (uint32_t q = 0; q < r; ++q)
                s += double(a[size_t(i) * r + q]) * b[size_t(q) * m + j];
            o[size_t(i) * m + j] = float(s);
        }
    return o;
}

// A module's factors: w1 [r1][c1], w2 [r2][c2], each whole or as a product of rank `rank1` / `rank2` (0: whole).
struct Module {
    std::string name;
    uint32_t r1, c1, r2, c2, rank1 = 0, rank2 = 0;
    std::optional<float> alpha;
    std::vector<float> w1, w2; // the factors as multiplied out
    double s = 1;              // what kron(w1, w2) is scaled by besides the add's scale
    void add(Writer& w)
    {
        const std::string p = "diffusion_model." + name;
        auto put = [&](const char* nm, uint32_t r, uint32_t c, uint32_t rank, std::vector<float>& out) {
            if (!rank) {
                out = randn(size_t(r) * c, 0.5f);
                w.ts[p + ".lokr_" + nm] = {{r, c}, out};
                return;
            }
            auto a = randn(size_t(r) * rank, 0.5f), b = randn(size_t(rank) * c, 0.5f);
            out = matmul(a, b, r, rank, c);
            w.ts[p + ".lokr_" + nm + "_a"] = {{r, rank}, a};
            w.ts[p + ".lokr_" + nm + "_b"] = {{rank, c}, b};
        };
        put("w1", r1, c1, rank1, w1);
        put("w2", r2, c2, rank2, w2);
        if (alpha) {
            w.ts[p + ".alpha"] = {{}, {*alpha}};
            if (rank1 || rank2)
                s = *alpha / double(rank2 ? rank2 : rank1);
        }
    }
    // kron(w1, w2) at row r, column c.
    double delta(uint32_t r, uint32_t c) const
    {
        return double(w1[(r / r2) * c1 + c / c2]) * w2[size_t(r % r2) * c2 + c % c2];
    }
};

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::println(stderr, "usage: lora_test <temporary dir>");
        return 2;
    }
    const auto dir = std::filesystem::path(argv[1]);
    mako::mtl::Context ctx;
    Harness h(ctx);
    const float add_scale = 0.7f;

    // A matrix of 24 rows of 40, the LoKr on rows 8 to 19 with up rows rotated by 4; each weight type its own.
    constexpr uint32_t kRows = 24, kCols = 40, kRow0 = 8, kAdapted = 12, kRot = 4;
    auto mod = [](std::string n, uint32_t r1, uint32_t c1, uint32_t r2, uint32_t c2, uint32_t rank1, uint32_t rank2,
                  std::optional<float> alpha) {
        Module m;
        m.name = std::move(n);
        m.r1 = r1, m.c1 = c1, m.r2 = r2, m.c2 = c2, m.rank1 = rank1, m.rank2 = rank2, m.alpha = alpha;
        return m;
    };
    std::vector<Module> mods = {
        mod("bf16", 3, 4, 4, 10, 0, 0, 3.0f),        // alpha with whole factors: 1
        mod("f16", 3, 4, 4, 10, 0, 2, 1.0f),         // w2 a product: alpha / its rank
        mod("i8", 3, 4, 4, 10, 2, 3, 6.0f),          // both: alpha / w2's rank
        mod("plain", 3, 4, 4, 10, 2, 0, std::nullopt), // no alpha: 1
        mod("cpu", 2, 5, 3, 2, 0, 0, std::nullopt),  // a 6 x 10 matrix on the CPU
    };
    Writer w;
    for (auto& m : mods)
        m.add(w);
    const auto file = dir / "lokr_test.safetensors";
    w.write(file);

    const Type types[] = {Type::BF16, Type::F16, Type::I8, Type::BF16};
    std::vector<std::vector<float>> before(4);
    std::vector<Runtime::Tensor> tensors(4);
    for (int i = 0; i < 4; ++i) {
        before[i] = randn(size_t(kRows) * kCols, 1.0f);
        auto& v = before[i];
        const Type t = types[i];
        MTL::Buffer* b = h.buffer(t == Type::I8 ? uint64_t(kRows) * (kCols + 4) : uint64_t(kRows) * kCols * 2);
        auto* p = static_cast<char*>(b->contents());
        for (uint32_t r = 0; r < kRows; ++r) {
            float mx = 0;
            for (uint32_t c = 0; c < kCols; ++c)
                mx = std::max(mx, std::abs(v[size_t(r) * kCols + c]));
            const float sc = mx / 127.0f;
            for (uint32_t c = 0; c < kCols; ++c) {
                float& x = v[size_t(r) * kCols + c];
                if (t == Type::BF16) {
                    const uint16_t q = to_bf16(x);
                    std::memcpy(p + (size_t(r) * kCols + c) * 2, &q, 2);
                    x = from_bf16(q);
                } else if (t == Type::F16) {
                    const __fp16 q = __fp16(x);
                    std::memcpy(p + (size_t(r) * kCols + c) * 2, &q, 2);
                    x = float(q);
                } else {
                    const int8_t q = int8_t(std::lround(x / sc));
                    p[size_t(r) * kCols + c] = char(q);
                    x = float(q) * sc;
                }
            }
            if (t == Type::I8)
                std::memcpy(p + uint64_t(kRows) * kCols + r * 4, &sc, 4);
        }
        tensors[i] = {b, 0, t, {kCols, kRows}};
        h.targets[mods[size_t(i)].name] = {&tensors[i], kRow0, kAdapted, kRot};
    }
    std::vector<float> cpu = randn(6 * 10, 1.0f), cpu0 = cpu;
    h.cpu["cpu"] = {&cpu, 10};

    try {
        h.add_lora(file.string(), 1.0f, false);
        check(false, "a LoKr refused unmerged");
    } catch (const std::exception& e) {
        check(std::string(e.what()).find("LoKr") != std::string::npos, std::format("refused unmerged: {}", e.what()));
    }
    const uint32_t done = h.add_lora(file.string(), add_scale);
    check(done == 5, std::format("{} modules adapted", done));

    for (int i = 0; i < 4; ++i) {
        const Module& m = mods[size_t(i)];
        const auto* p = static_cast<const char*>(tensors[size_t(i)].buf->contents());
        double worst = 0, scale_max = 0;
        bool outside = true;
        for (uint32_t r = 0; r < kRows; ++r) {
            const bool in = r >= kRow0 && r < kRow0 + kAdapted;
            float sc = 0;
            if (types[i] == Type::I8)
                std::memcpy(&sc, p + uint64_t(kRows) * kCols + r * 4, 4);
            for (uint32_t c = 0; c < kCols; ++c) {
                const size_t at = size_t(r) * kCols + c;
                float got;
                if (types[i] == Type::BF16) {
                    uint16_t q;
                    std::memcpy(&q, p + at * 2, 2);
                    got = from_bf16(q);
                } else if (types[i] == Type::F16) {
                    __fp16 q;
                    std::memcpy(&q, p + at * 2, 2);
                    got = float(q);
                } else {
                    got = float(int8_t(p[at])) * sc;
                }
                const double want =
                    before[size_t(i)][at] +
                    (in ? add_scale * m.s * m.delta((r - kRow0 + kRot) % kAdapted, c) : 0.0);
                if (!in) {
                    outside = outside && got == before[size_t(i)][at];
                    continue;
                }
                worst = std::max(worst, std::abs(got - want));
                scale_max = std::max(scale_max, std::abs(want));
            }
        }
        // Rounding of the result: bfloat 2^-8, half 2^-11, int8 half a step of the row's maximum (at most 1/254).
        const double tol = types[i] == Type::BF16 ? 0x1p-8 : types[i] == Type::F16 ? 0x1p-11 : 1.0 / 254;
        check(worst <= tol * scale_max,
              std::format("{}: max error {:.2e} (largest value {:.2f}, scale {:.3f})", m.name, worst, scale_max,
                          m.s));
        check(outside, std::format("{}: rows outside the adapted ones untouched", m.name));
    }
    {
        const Module& m = mods[4];
        double worst = 0;
        for (uint32_t r = 0; r < 6; ++r)
            for (uint32_t c = 0; c < 10; ++c)
                worst = std::max(worst, std::abs(cpu[r * 10 + c] - (cpu0[r * 10 + c] + add_scale * m.delta(r, c))));
        check(worst < 1e-5, std::format("cpu: max error {:.2e}", worst));
    }
    std::filesystem::remove(file);
    std::println("{}", failures ? std::format("{} FAILED", failures) : "all passed");
    return failures ? 1 : 0;
}
