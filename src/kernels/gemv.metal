// GEMV kernels for shapes the per-format kernels handle poorly; fp32 activations.
#include <metal_stdlib>
#include "args.h"
using namespace metal;


// Short rows (k <= 512), which the per-format kernels spread over 32 lanes per row and leave mostly idle: four
// lanes per row, x staged in threadgroup memory, each weight read once for all the tokens. Threadgroups of 256
// threads (64 rows). F32 or Q8_0 weights.
template <bool Q8>
kernel void gemv_short(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]], constant ShortArgs& a [[buffer(3)]],
                       uint tid [[thread_position_in_threadgroup]], uint tg [[threadgroup_position_in_grid]])
{
    constexpr uint MT = 8;
    threadgroup float xs[MT][512];
    for (uint t = 0; t < a.tokens; ++t)
        for (uint i = tid; i < a.k; i += 256)
            xs[t][i] = x[uint64_t(t) * a.k + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tg * 64 + tid / 4, lane = tid % 4;
    float acc[MT] = {};
    if (row < a.n) {
        device const uchar* r = w + uint64_t(row) * a.row_bytes;
        if (Q8) {
            for (uint b = lane; b < a.k / 32; b += 4) {
                device const uchar* blk = r + b * 34;
                const float d = float(*reinterpret_cast<device const half*>(blk));
                device const char* q = reinterpret_cast<device const char*>(blk + 2);
                for (uint t = 0; t < a.tokens; ++t) {
                    float s = 0.0f;
                    for (uint i = 0; i < 32; ++i)
                        s += float(q[i]) * xs[t][b * 32 + i];
                    acc[t] += d * s;
                }
            }
        } else {
            device const float4* r4 = reinterpret_cast<device const float4*>(r);
            for (uint i = lane; i < a.k / 4; i += 4) {
                const float4 wv = r4[i];
                for (uint t = 0; t < a.tokens; ++t)
                    acc[t] += dot(wv, reinterpret_cast<threadgroup const float4*>(xs[t])[i]);
            }
        }
    }
    for (uint t = 0; t < a.tokens; ++t) {
        const float v = quad_sum(acc[t]);
        if (row < a.n && lane == 0)
            y[uint64_t(t) * a.n + row] = v;
    }
}

template [[host_name("gemv_short_f32")]] kernel void gemv_short<false>(device const uchar*, device const float*,
                                                                       device float*, constant ShortArgs&, uint, uint);
template [[host_name("gemv_short_q8_0")]] kernel void gemv_short<true>(device const uchar*, device const float*,
                                                                       device float*, constant ShortArgs&, uint, uint);


// gemv_short over a batch of matrices (threadgroup rows y: the matrix), each with its own x rows: per-head
// projections of several tokens laid out token by token. Each row's sums as gemv_short forms them.
template <bool Q8>
kernel void gemv_short_batch(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                             device float* y [[buffer(2)]], constant ShortBatchArgs& a [[buffer(3)]],
                             uint2 tid2 [[thread_position_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]])
{
    constexpr uint MT = 8;
    threadgroup float xs[MT][512];
    const uint mat = tg.y, tid = tid2.x;
    for (uint t = 0; t < a.tokens; ++t)
        for (uint i = tid; i < a.k; i += 256)
            xs[t][i] = x[uint64_t(t) * a.x_tok + uint64_t(mat) * a.x_mat + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tg.x * 64 + tid / 4, lane = tid % 4;
    float acc[MT] = {};
    if (row < a.n) {
        device const uchar* r = w + uint64_t(mat) * a.w_mat + uint64_t(row) * a.row_bytes;
        if (Q8) {
            for (uint b = lane; b < a.k / 32; b += 4) {
                device const uchar* blk = r + b * 34;
                const float d = float(*reinterpret_cast<device const half*>(blk));
                device const char* q = reinterpret_cast<device const char*>(blk + 2);
                for (uint t = 0; t < a.tokens; ++t) {
                    float s = 0.0f;
                    for (uint i = 0; i < 32; ++i)
                        s += float(q[i]) * xs[t][b * 32 + i];
                    acc[t] += d * s;
                }
            }
        } else {
            device const float4* r4 = reinterpret_cast<device const float4*>(r);
            for (uint i = lane; i < a.k / 4; i += 4) {
                const float4 wv = r4[i];
                for (uint t = 0; t < a.tokens; ++t)
                    acc[t] += dot(wv, reinterpret_cast<threadgroup const float4*>(xs[t])[i]);
            }
        }
    }
    for (uint t = 0; t < a.tokens; ++t) {
        const float v = quad_sum(acc[t]);
        if (row < a.n && lane == 0)
            y[uint64_t(t) * a.y_tok + uint64_t(mat) * a.y_mat + row] = v;
    }
}

template [[host_name("gemv_short_batch_f32")]] kernel void gemv_short_batch<false>(
    device const uchar*, device const float*, device float*, constant ShortBatchArgs&, uint2, uint2);
template [[host_name("gemv_short_batch_q8_0")]] kernel void gemv_short_batch<true>(
    device const uchar*, device const float*, device float*, constant ShortBatchArgs&, uint2, uint2);


// BF16 weights (rows of k) over NT tokens (1 to 4): each weight read once for all of them, a token's sums the same
// for any NT. Up to 4 independent GEMVs (jobs) in one dispatch, job j from threadgroup tg0 on; a threadgroup of NSG
// simdgroups takes R rows, its lanes V values at a time.
template <int NT>
kernel void gemv_dense(device const bfloat* w0 [[buffer(0)]], device const bfloat* w1 [[buffer(1)]],
                       device const bfloat* w2 [[buffer(2)]], device const bfloat* w3 [[buffer(3)]],
                       device const float* x0 [[buffer(4)]], device const float* x1 [[buffer(5)]],
                       device const float* x2 [[buffer(6)]], device const float* x3 [[buffer(7)]],
                       device float* y0 [[buffer(8)]], device float* y1 [[buffer(9)]], device float* y2 [[buffer(10)]],
                       device float* y3 [[buffer(11)]], constant DenseArgs& args [[buffer(12)]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint tg [[threadgroup_position_in_grid]])
{
    constexpr int R = 2, NSG = 4, V = 8;
    uint j = 0;
    for (uint i = 1; i < args.jobs; ++i)
        j += tg >= args.job[i].tg0;
    constant DenseJob& a = args.job[j];
    device const bfloat* w = j == 0 ? w0 : j == 1 ? w1 : j == 2 ? w2 : w3;
    device const float* x = j == 0 ? x0 : j == 1 ? x1 : j == 2 ? x2 : x3;
    device float* y = j == 0 ? y0 : j == 1 ? y1 : j == 2 ? y2 : y3;
    const uint row0 = (tg - a.tg0) * R;
    float acc[NT][R];
    for (int t = 0; t < NT; ++t)
        for (int r = 0; r < R; ++r)
            acc[t][r] = 0.0f;
    device const bfloat* rows[R];
    for (int r = 0; r < R; ++r)
        rows[r] = w + uint64_t(min(row0 + r, a.n - 1)) * a.k;
    for (uint i = (sg * 32 + lane) * V; i < a.k; i += NSG * 32 * V) {
        float4 xv[NT][V / 4];
        for (int t = 0; t < NT; ++t)
            for (int c = 0; c < V / 4; ++c) {
                const float4 xf = *reinterpret_cast<device const float4*>(x + uint64_t(t) * a.ldx + i + 4 * c);
                xv[t][c] = a.bf16_x ? float4(bfloat4(xf)) : xf;
            }
        for (int r = 0; r < R; ++r) {
            float4 wv[V / 4];
            for (int c = 0; c < V / 4; ++c)
                wv[c] = float4(*reinterpret_cast<device const bfloat4*>(rows[r] + i + 4 * c));
            for (int t = 0; t < NT; ++t)
                for (int c = 0; c < V / 4; ++c)
                    acc[t][r] += dot(wv[c], xv[t][c]);
        }
    }
    threadgroup float part[NSG][NT * R];
    for (int t = 0; t < NT; ++t)
        for (int r = 0; r < R; ++r) {
            const float v = simd_sum(acc[t][r]);
            if (lane == 0)
                part[sg][t * R + r] = v;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = sg * 32 + lane;
    if (e < uint(NT * R)) {
        float s = 0.0f;
        for (int g = 0; g < NSG; ++g)
            s += part[g][e];
        const uint t = e / R, row = row0 + e % R;
        if (row < a.n) {
            device float* o = y + uint64_t(t) * a.ldy + row;
            *o = a.acc ? *o + s : s;
        }
    }
}

#define GEMV_DENSE(nt)                                                                                               \
    template [[host_name("gemv_dense_bf16_" #nt)]] kernel void gemv_dense<nt>(                                       \
        device const bfloat*, device const bfloat*, device const bfloat*, device const bfloat*, device const float*, \
        device const float*, device const float*, device const float*, device float*, device float*, device float*,  \
        device float*, constant DenseArgs&, uint, uint, uint);
GEMV_DENSE(1)
GEMV_DENSE(2)
GEMV_DENSE(3)
GEMV_DENSE(4)
