// Builds the 90-number policy input for every robot in one launch. One thread per robot.
// Layout and scaling follow core.compute_obs.
#include "kernels.h"
#include "math3.h"

namespace {
__global__ void observation(ObsInputs s, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    constexpr int J = kJoints;
    float* o = out + i * kObs;
    const auto put = [&](int at, float v) { o[at] = fminf(fmaxf(v, -10.0f), 10.0f); };
    const auto put3 = [&](int at, float3 v, float k) {
        put(at, k * v.x), put(at + 1, k * v.y), put(at + 2, k * v.z);
    };
    const auto clamp3 = [](float3 v) {
        return make_float3(fminf(fmaxf(v.x, -3.0f), 3.0f), fminf(fmaxf(v.y, -3.0f), 3.0f),
                           fminf(fmaxf(v.z, -3.0f), 3.0f));
    };
    const float4 quat = make_float4(s.base_quat[4 * i], s.base_quat[4 * i + 1], s.base_quat[4 * i + 2],
                                    s.base_quat[4 * i + 3]);
    const float3 base = load3(s.base_pos, i), ball = load3(s.ball_pos, i), foot = load3(s.foot_pos, 2 * i + 1);

    put3(0, rotate_inverse(quat, load3(s.base_ang, i)), 0.25f);
    put3(3, rotate_inverse(quat, make_float3(0, 0, -1)), 1.0f);
    for (int j = 0; j < J; ++j) {
        put(6 + j, s.q[i * J + j] - s.default_q[j]);
        put(6 + J + j, 0.05f * s.dq[i * J + j]);
        put(6 + 2 * J + j, s.last_action[i * J + j]);
    }
    put3(75, clamp3(rotate_inverse(quat, ball - base)), 1.0f);
    put3(78, rotate_inverse(quat, load3(s.ball_vel, i)), 0.2f);
    put3(81, clamp3(rotate_inverse(quat, ball - foot)), 1.0f);
    const float tx = -ball.x, ty = s.target[2 * i] - ball.y;
    const float dist = fmaxf(sqrtf(tx * tx + ty * ty), 1e-3f);
    put3(84, rotate_inverse(quat, make_float3(tx / dist, ty / dist, (s.target[2 * i + 1] - ball.z) / dist)), 1.0f);
    put(87, 0.125f * dist);
    put(88, s.time_left[i]);
    put(89, s.kicked[i] ? 1.0f : 0.0f);
}
}  // namespace

void observation_launch(ObsInputs s, int n, float* out, cudaStream_t stream) {
    observation<<<(n + 127) / 128, 128, 0, stream>>>(s, n, out);
}
