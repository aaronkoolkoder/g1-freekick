#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

constexpr int kJoints = 23, kObs = 90, kRewards = 25, kDense = 16;

struct ObsInputs {
    const float *base_pos, *base_quat, *base_ang, *q, *dq, *default_q, *last_action, *ball_pos, *ball_vel, *foot_pos,
        *target, *time_left;
    const bool* kicked;
};

struct RewardInputs {
    const float *base_pos, *base_vel, *gravity, *q, *dq, *default_q, *q_lo, *q_hi, *torque, *action, *last_action,
        *foot_pos, *foot_vel, *ball_pos, *target, *time, *cross_err, *shot_speed, *aim_dy, *aim_dz, *inside, *sidespin, *ready, *backswing, *last_dq, *dq_max, *weights;
    const bool *kicked, *shot, *scored, *body_touch, *fell;
};

struct FlightParams {
    float air, restitution, friction, roll, radius;
};

template <typename T>
struct PolicyWeights {
    const float *mean, *inv_std;
    const T* w[4];
    const float* b[4];
};

void flight_launch(const float* pos, const float* vel, const float* ang, int n, FlightParams c, float* y, float* z,
                   float* t, bool* hit, cudaStream_t s);
void policy32_launch(PolicyWeights<float> p, const float* obs, int n, float* act, cudaStream_t s);
void policy16_launch(PolicyWeights<half> p, const float* obs, int n, float* act, cudaStream_t s);
void observation_launch(ObsInputs s, int n, float* out, cudaStream_t stream);
void reward_launch(RewardInputs s, int n, float dt, float* total, float* terms, cudaStream_t stream);
