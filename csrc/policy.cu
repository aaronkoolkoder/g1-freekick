// The whole actor network in one kernel launch: normalise, 90-512-256-128-23 with ELU, for every robot.
//
// One block owns a tile of robots, and the matrix products are blocked the way a BLAS library does it:
//  - Panels. Weights are stored as [neuron / P][input][neuron % P], so a thread (or warp) reads its weights as one
//    dense stream.
//  - Register blocking. Sums for several neurons and several robots stay in registers, so every value loaded is used
//    many times. The memory ports of a Turing SM deliver far fewer numbers per clock than its multipliers consume.
//  - In-place layers. Nothing is written until all sums of a layer are finished, so the output can overwrite the
//    input. One buffer of 512 values per robot is enough, which doubles the tile and halves the weight traffic.
//  - Batched weight loads (FP32 only, no gain in FP16). Weights mostly come from the slower L2 cache; loading four
//    steps at once pays for that wait once per batch.
// Layers are padded with zeros to multiples of a panel (FusedPolicy in g1fk/kernels.py).
#include <mma.h>

#include "kernels.h"

namespace {
constexpr int kIn = 90, kH1 = 512, kH2 = 256, kH3 = 128, kOut = 23, kInPad = 96, kOutPad = 32, kThreads = 256;

__device__ __forceinline__ float elu(float x) { return x > 0.0f ? x : expm1f(x); }

__device__ __forceinline__ void put(float* to, float v) { *to = v; }
__device__ __forceinline__ void put(half* to, float v) { *to = __float2half(v); }

// Buffers are laid out [neuron][robot]; neighbouring threads read neighbouring inputs of one robot.
template <int TILE, typename T>
__device__ __forceinline__ void load_input(const float* __restrict__ obs, const float* __restrict__ mean,
                                           const float* __restrict__ inv_std, int n, T* x) {
    const int first = blockIdx.x * TILE;
#pragma unroll
    for (int j = 0; j < kInPad * TILE / kThreads; ++j) {
        const int i = threadIdx.x + j * kThreads, k = i % kInPad, r = i / kInPad;
        put(x + k * TILE + r, first + r < n && k < kIn ? (obs[(first + r) * kIn + k] - mean[k]) * inv_std[k] : 0.0f);
    }
    __syncthreads();
}

template <int TILE>
__device__ __forceinline__ void store_output(const float* x, int n, float* __restrict__ act) {
    const int first = blockIdx.x * TILE;
    for (int i = threadIdx.x; i < kOut * TILE; i += kThreads) {
        const int k = i % kOut, r = i / kOut;
        if (first + r < n) act[(first + r) * kOut + k] = x[k * TILE + r];
    }
}

// ---- FP32 -----------------------------------------------------------------------------------------------------
// A thread sums kPanel32 neurons for kCols robots. Layers with fewer than 512 neurons would leave threads idle, so
// their inputs are split into PARTS ranges that are summed separately and added up at the end.
constexpr int kTile32 = 32, kPanel32 = 8, kCols = 8, kAhead32 = 4;

__device__ __forceinline__ void unpack(float4 v, float* out) { out[0] = v.x, out[1] = v.y, out[2] = v.z, out[3] = v.w; }

template <int IN, int OUT, bool ACT>
__device__ __forceinline__ void layer32(const float* __restrict__ w, const float* __restrict__ b, float* x) {
    constexpr int PER_PART = OUT / kPanel32 * (kTile32 / kCols), PARTS = kThreads / PER_PART, STEPS = IN / PARTS;
    static_assert(PER_PART * PARTS == kThreads && STEPS * PARTS == IN && STEPS % kAhead32 == 0);
    const int t = threadIdx.x % PER_PART, part = threadIdx.x / PER_PART;
    const int col = t % (kTile32 / kCols) * kCols, row = t / (kTile32 / kCols) * kPanel32;

    float acc[kPanel32][kCols];
#pragma unroll
    for (int i = 0; i < kPanel32; ++i)
#pragma unroll
        for (int j = 0; j < kCols; ++j) acc[i][j] = 0.0f;
    const float4* pw = reinterpret_cast<const float4*>(w + row * IN + part * STEPS * kPanel32);
    const float4* px = reinterpret_cast<const float4*>(x + part * STEPS * kTile32 + col);
    for (int k = 0; k < STEPS; k += kAhead32) {
        float wk[kAhead32][kPanel32];
#pragma unroll
        for (int i = 0; i < kAhead32 * kPanel32 / 4; ++i) unpack(*pw++, &wk[0][0] + 4 * i);
#pragma unroll
        for (int s = 0; s < kAhead32; ++s, px += kTile32 / 4) {
            float xk[kCols];
#pragma unroll
            for (int j = 0; j < kCols / 4; ++j) unpack(px[j], xk + 4 * j);
#pragma unroll
            for (int i = 0; i < kPanel32; ++i)
#pragma unroll
                for (int j = 0; j < kCols; ++j) acc[i][j] += wk[s][i] * xk[j];
        }
    }
    __syncthreads();  // everyone has read the input, so it can be overwritten
#pragma unroll
    for (int i = 0; i < kPanel32; ++i)
#pragma unroll
        for (int j = 0; j < kCols; ++j) x[(part * OUT + row + i) * kTile32 + col + j] = acc[i][j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < OUT * kTile32 / kThreads; ++j) {
        const int i = threadIdx.x + j * kThreads;
        float sum = b[i / kTile32];
#pragma unroll
        for (int q = 0; q < PARTS; ++q) sum += x[q * OUT * kTile32 + i];
        x[i] = ACT ? elu(sum) : sum;
    }
    __syncthreads();
}

__global__ void policy32(PolicyWeights<float> p, const float* __restrict__ obs, int n, float* __restrict__ act) {
    __shared__ __align__(16) float x[kH1 * kTile32];
    load_input<kTile32>(obs, p.mean, p.inv_std, n, x);
    layer32<kInPad, kH1, true>(p.w[0], p.b[0], x);
    layer32<kH1, kH2, true>(p.w[1], p.b[1], x);
    layer32<kH2, kH3, true>(p.w[2], p.b[2], x);
    layer32<kH3, kOutPad, false>(p.w[3], p.b[3], x);
    store_output<kTile32>(x, n, act);
}

// ---- FP16 on the tensor cores ---------------------------------------------------------------------------------
// Products are FP16, sums are FP32. The same blocking with 16 x 16 tiles instead of numbers and warps instead of
// threads. The bias is stored replicated 16 times so it can be loaded straight into an accumulator tile, because the
// position of an element inside a fragment is unspecified.
constexpr int kTile16 = 64, kPanel16 = 16, kColTiles = kTile16 / 16, kWarps = kThreads / 32;
using namespace nvcuda;

template <int IN, int OUT, bool ACT>
__device__ __forceinline__ void layer16(const half* __restrict__ w, const float* __restrict__ b, half* x, float* out32) {
    constexpr int ROW_TILES = OUT / 16 > kWarps ? OUT / 16 / kWarps : 1;  // tiles of 16 neurons per warp
    static_assert(IN % 16 == 0 && OUT % 16 == 0, "pad the layer");
    const int row = threadIdx.x / 32 * ROW_TILES * 16;
    const bool busy = row < OUT;  // the same for a whole warp, as WMMA requires
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[ROW_TILES][kColTiles];
    if (busy) {
#pragma unroll
        for (int i = 0; i < ROW_TILES; ++i)
#pragma unroll
            for (int j = 0; j < kColTiles; ++j)
                wmma::load_matrix_sync(acc[i][j], b + (row + i * 16) * 16, 16, wmma::mem_row_major);
        for (int k = 0; k < IN; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> fw[ROW_TILES];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fx[kColTiles];
#pragma unroll
            for (int i = 0; i < ROW_TILES; ++i)
                wmma::load_matrix_sync(fw[i], w + (row + i * 16) * IN + k * kPanel16, kPanel16);
#pragma unroll
            for (int j = 0; j < kColTiles; ++j) wmma::load_matrix_sync(fx[j], x + k * kTile16 + j * 16, kTile16);
#pragma unroll
            for (int i = 0; i < ROW_TILES; ++i)
#pragma unroll
                for (int j = 0; j < kColTiles; ++j) wmma::mma_sync(acc[i][j], fw[i], fx[j], acc[i][j]);
        }
    }
    __syncthreads();  // everyone has read the input, so it can be overwritten
    if (busy)
#pragma unroll
        for (int i = 0; i < ROW_TILES; ++i)
#pragma unroll
            for (int j = 0; j < kColTiles; ++j) {
                const int at = (row + i * 16) * kTile16 + j * 16;
                if (ACT) {
                    wmma::fragment<wmma::accumulator, 16, 16, 16, half> h;
#pragma unroll
                    for (int e = 0; e < h.num_elements; ++e) h.x[e] = __float2half(elu(acc[i][j].x[e]));
                    wmma::store_matrix_sync(x + at, h, kTile16, wmma::mem_row_major);
                } else {
                    wmma::store_matrix_sync(out32 + at, acc[i][j], kTile16, wmma::mem_row_major);
                }
            }
    __syncthreads();
}

__global__ void policy16(PolicyWeights<half> p, const float* __restrict__ obs, int n, float* __restrict__ act) {
    __shared__ __align__(32) half x[kH1 * kTile16];  // load_matrix_sync wants 256-bit alignment
    float* out = reinterpret_cast<float*>(x);
    load_input<kTile16>(obs, p.mean, p.inv_std, n, x);
    layer16<kInPad, kH1, true>(p.w[0], p.b[0], x, nullptr);
    layer16<kH1, kH2, true>(p.w[1], p.b[1], x, nullptr);
    layer16<kH2, kH3, true>(p.w[2], p.b[2], x, nullptr);
    layer16<kH3, kOutPad, false>(p.w[3], p.b[3], x, out);
    store_output<kTile16>(out, n, act);
}
}  // namespace

void policy32_launch(PolicyWeights<float> p, const float* obs, int n, float* act, cudaStream_t s) {
    policy32<<<(n + kTile32 - 1) / kTile32, kThreads, 0, s>>>(p, obs, n, act);
}

void policy16_launch(PolicyWeights<half> p, const float* obs, int n, float* act, cudaStream_t s) {
    policy16<<<(n + kTile16 - 1) / kTile16, kThreads, 0, s>>>(p, obs, n, act);
}
