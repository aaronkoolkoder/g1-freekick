#pragma once
#include <cuda_runtime.h>

__device__ __forceinline__ float3 load3(const float* p, int i) {
    return make_float3(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
}
__device__ __forceinline__ float3 operator-(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ __forceinline__ float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
// q is stored (w, x, y, z) in the fields x, y, z, w of a float4, in that order.
__device__ __forceinline__ float3 rotate_inverse(float4 q, float3 v) {
    const float3 u = make_float3(-q.y, -q.z, -q.w);
    float3 t = cross(u, v);
    t = make_float3(2 * t.x, 2 * t.y, 2 * t.z);
    const float3 c = cross(u, t);
    return make_float3(v.x + q.x * t.x + c.x, v.y + q.x * t.y + c.y, v.z + q.x * t.z + c.z);
}
