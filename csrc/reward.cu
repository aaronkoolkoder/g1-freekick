// All reward terms for every robot in one launch. One thread per robot, terms ordered as core.REWARDS.
#include "kernels.h"
#include "math3.h"

namespace {
__device__ __forceinline__ float sq(float x) { return x * x; }

__global__ void reward(RewardInputs s, int n, float dt, float* __restrict__ total, float* __restrict__ terms) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    constexpr int J = kJoints;
    const bool after = s.kicked[i], before = !after;
    const float3 ball = load3(s.ball_pos, i), g = load3(s.gravity, i), bv = load3(s.base_vel, i);
    const float3 left = load3(s.foot_pos, 2 * i), right = load3(s.foot_pos, 2 * i + 1);
    const float3 lv = load3(s.foot_vel, 2 * i), rv = load3(s.foot_vel, 2 * i + 1);

    // One pass over the joints covers seven terms.
    float pose = 0, rate = 0, speed = 0, torque = 0, over = 0, arms = 0, acc = 0;
    for (int j = 0; j < J; ++j) {
        const int k = i * J + j;
        const float q = s.q[k];
        pose += sq(q - s.default_q[j]);
        if (j >= 13) arms += sq(q - s.default_q[j]);
        acc += sq(s.dq[k] - s.last_dq[k]);
        rate += sq(s.action[k] - s.last_action[k]);
        speed += sq(s.dq[k]);
        torque += sq(s.torque[k]);
        over += fmaxf(q - s.q_hi[j], 0.0f) + fmaxf(s.q_lo[j] - q, 0.0f) +
                0.05f * fmaxf(fabsf(s.dq[k]) - 0.9f * s.dq_max[j], 0.0f);
    }
    pose /= J;
    rate /= J;

    const float ax = -ball.x, ay = s.target[2 * i] - ball.y;
    const float an = fmaxf(sqrtf(ax * ax + ay * ay), 1e-3f);
    const float3 gap = ball - right;
    const float dist = sqrtf(sq(gap.x) + sq(gap.y) + sq(gap.z));
    const float near = expf(-sq(fmaxf(dist - 0.2f, 0.0f) / 0.2f));
    const float swing = (rv.x * ax + rv.y * ay) / an;
    const bool pl = left.z < 0.055f, pr = right.z < 0.055f;
    const float slip = (pl ? sq(lv.x) + sq(lv.y) : 0.0f) + (pr ? sq(rv.x) + sq(rv.y) : 0.0f);
    const float stride = sqrtf(sq(left.x - right.x) + sq(left.y - right.y));
    const float base_speed2 = sq(bv.x) + sq(bv.y) + sq(bv.z);
    const bool shot = s.shot[i], scored = s.scored[i];

    const float v = s.shot_speed[i], struck = shot ? s.ready[i] * fminf(fmaxf(v / 3.0f, 0.0f), 1.0f) : 0.0f;
    const float pace = fminf(fmaxf(v / 18.0f, 0.0f), 1.0f) * expf(-sq(fmaxf(v - 24.0f, 0.0f) / 1.5f));
    const auto close = [](float e) { return 0.4f * expf(-sq(e)) + 0.6f * expf(-sq(e / 0.25f)); };

    const float t[kRewards] = {
        1.0f,
        expf(-(sq(g.x) + sq(g.y)) / 0.1f),
        sq(fmaxf(0.77f - s.base_pos[3 * i + 2], 0.0f)),
        before ? near : 0.0f,
        before ? near * fminf(fmaxf(swing, 0.0f), 4.0f) / 4.0f : 0.0f,
        before && s.time[i] > 1.6f ? 1.0f : 0.0f,
        after && pl && pr ? expf(-base_speed2 / 0.25f) : 0.0f,
        expf(-pose / 0.1f) * (after ? 1.0f : 0.3f),
        rate,
        speed,
        torque,
        over,
        slip,
        after ? 1.0f - fminf(fmaxf((stride - 0.3f) / 0.5f, 0.0f), 1.0f) : 0.0f,
        arms,
        acc,
        shot ? s.ready[i] * pace : 0.0f,
        shot ? s.ready[i] * 0.5f * (close(s.aim_dy[i]) + close(s.aim_dz[i])) : 0.0f,
        struck * fminf(fmaxf(s.inside[i] / 0.7f, 0.0f), 1.0f),
        struck * fminf(fmaxf(0.11f * s.sidespin[i] / (0.35f * fmaxf(v, 3.0f)), 0.0f), 1.0f),
        struck * s.backswing[i],
        scored ? 1.0f : 0.0f,
        scored ? close(s.cross_err[i]) : 0.0f,
        s.body_touch[i] ? 1.0f : 0.0f,
        s.fell[i] ? 1.0f : 0.0f,
    };
    float sum = 0;
    for (int k = 0; k < kRewards; ++k) {
        const float value = t[k] * s.weights[k] * (k < kDense ? dt : 1.0f);
        terms[i * kRewards + k] = value;
        sum += value;
    }
    total[i] = sum;
}
}  // namespace

void reward_launch(RewardInputs s, int n, float dt, float* total, float* terms, cudaStream_t stream) {
    reward<<<(n + 127) / 128, 128, 0, stream>>>(s, n, dt, total, terms);
}
