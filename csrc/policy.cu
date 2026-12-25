// The whole actor network in one kernel launch: normalise, 90-512-256-128-23 with ELU, for every robot.
// A block owns a tile of robots and keeps all activations in shared memory, so nothing but the weights,
// the observations and the final actions touches global memory.
#include <mma.h>

#include "kernels.h"

namespace {
constexpr int kIn = 90, kH1 = 512, kH2 = 256, kH3 = 128, kOut = 23;

__device__ __forceinline__ float elu(float x) { return x > 0.0f ? x : expm1f(x); }

// ---- FP32 -----------------------------------------------------------------------------------------------------
constexpr int kTile32 = 16, kThreads32 = 256;

// Each thread computes one output neuron for all robots in the tile, so every weight is fetched once per tile.
template <int IN, int OUT, bool ACT>
__device__ __forceinline__ void layer32(const float* __restrict__ w, const float* __restrict__ b, const float* in,
                                        float* out) {
    for (int o = threadIdx.x; o < OUT; o += kThreads32) {
        float acc[kTile32];
        for (int r = 0; r < kTile32; ++r) acc[r] = b[o];
        const float* row = w + o * IN;
        for (int k = 0; k < IN; ++k) {
            const float wk = row[k];
#pragma unroll
            for (int r = 0; r < kTile32; ++r) acc[r] += wk * in[k * kTile32 + r];
        }
        for (int r = 0; r < kTile32; ++r) out[o * kTile32 + r] = ACT ? elu(acc[r]) : acc[r];
    }
    __syncthreads();
}

__global__ void policy32(PolicyWeights<float> p, const float* __restrict__ obs, int n, float* __restrict__ act) {
    __shared__ float a[kH1 * kTile32], b[kH2 * kTile32];
    const int first = blockIdx.x * kTile32;
    for (int i = threadIdx.x; i < kIn * kTile32; i += kThreads32) {
        const int k = i / kTile32, r = first + i % kTile32;
        b[i] = r < n ? (obs[r * kIn + k] - p.mean[k]) * p.inv_std[k] : 0.0f;
    }
    __syncthreads();
    layer32<kIn, kH1, true>(p.w[0], p.b[0], b, a);
    layer32<kH1, kH2, true>(p.w[1], p.b[1], a, b);
    layer32<kH2, kH3, true>(p.w[2], p.b[2], b, a);
    layer32<kH3, kOut, false>(p.w[3], p.b[3], a, b);
    for (int i = threadIdx.x; i < kOut * kTile32; i += kThreads32) {
        const int r = first + i % kTile32;
        if (r < n) act[r * kOut + i / kTile32] = b[i];
    }
}

// ---- FP16 on the tensor cores ---------------------------------------------------------------------------------
// Products are FP16, sums are FP32. Weight rows and columns are padded to multiples of 16; the bias is stored
// replicated 16 times so it can be loaded straight into the accumulator tile.
constexpr int kTile16 = 32, kThreads16 = 256, kWarps16 = kThreads16 / 32;
using namespace nvcuda;

template <int IN, int OUT, bool ACT>
__device__ __forceinline__ void layer16(const half* w, const float* b, const half* in, half* out, float* out32) {
    static_assert(IN % 16 == 0 && OUT % 16 == 0, "pad the layer");
    const int warp = threadIdx.x / 32;
    // tiles: OUT/16 rows of neurons by kTile16/16 columns of robots
    for (int tile = warp; tile < OUT / 16 * (kTile16 / 16); tile += kWarps16) {
        const int row = tile / (kTile16 / 16) * 16, col = tile % (kTile16 / 16) * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::load_matrix_sync(acc, b + row * 16, 16, wmma::mem_row_major);
        for (int k = 0; k < IN; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fw;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fx;
            wmma::load_matrix_sync(fw, w + row * IN + k, IN);
            wmma::load_matrix_sync(fx, in + k * kTile16 + col, kTile16);
            wmma::mma_sync(acc, fw, fx, acc);
        }
        if (ACT) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> h;
            for (int i = 0; i < acc.num_elements; ++i) h.x[i] = __float2half(elu(acc.x[i]));
            wmma::store_matrix_sync(out + row * kTile16 + col, h, kTile16, wmma::mem_row_major);
        } else {
            wmma::store_matrix_sync(out32 + row * kTile16 + col, acc, kTile16, wmma::mem_row_major);
        }
    }
    __syncthreads();
}

__global__ void policy16(PolicyWeights<half> p, const float* __restrict__ obs, int n, float* __restrict__ act) {
    __shared__ __align__(16) half a[kH1 * kTile16], b[kH2 * kTile16];
    constexpr int in_pad = 96, out_pad = 32;
    const int first = blockIdx.x * kTile16;
    for (int i = threadIdx.x; i < in_pad * kTile16; i += kThreads16) {
        const int k = i / kTile16, r = first + i % kTile16;
        b[i] = __float2half(r < n && k < kIn ? (obs[r * kIn + k] - p.mean[k]) * p.inv_std[k] : 0.0f);
    }
    __syncthreads();
    layer16<in_pad, kH1, true>(p.w[0], p.b[0], b, a, nullptr);
    layer16<kH1, kH2, true>(p.w[1], p.b[1], a, b, nullptr);
    layer16<kH2, kH3, true>(p.w[2], p.b[2], b, a, nullptr);
    float* out = reinterpret_cast<float*>(b);
    layer16<kH3, out_pad, false>(p.w[3], p.b[3], a, nullptr, out);
    for (int i = threadIdx.x; i < kOut * kTile16; i += kThreads16) {
        const int r = first + i % kTile16;
        if (r < n) act[r * kOut + i / kTile16] = out[i];
    }
}
}  // namespace

void policy32_launch(PolicyWeights<float> p, const float* obs, int n, float* act, cudaStream_t s) {
    policy32<<<(n + kTile32 - 1) / kTile32, kThreads32, 0, s>>>(p, obs, n, act);
}

void policy16_launch(PolicyWeights<half> p, const float* obs, int n, float* act, cudaStream_t s) {
    policy16<<<(n + kTile16 - 1) / kTile16, kThreads16, 0, s>>>(p, obs, n, act);
}
