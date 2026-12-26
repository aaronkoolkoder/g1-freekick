// Batched ball-flight checker: one thread per ball integrates it to the goal line.
// Same integrator, step by step, as core.predict_crossing.
#include "kernels.h"

namespace {
constexpr float kDt = 0.01f, kGravity = 9.81f, kMagnusMax = 0.35f;
constexpr int kSteps = 550;
constexpr float kSpinDecel = 7.3f;

__global__ void flight(const float* __restrict__ pos, const float* __restrict__ vel, const float* __restrict__ ang,
                       int n, FlightParams c, float* __restrict__ out_y, float* __restrict__ out_z,
                       float* __restrict__ out_t, bool* __restrict__ out_hit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float px = pos[3 * i], py = pos[3 * i + 1], pz = pos[3 * i + 2];
    float vx = vel[3 * i], vy = vel[3 * i + 1], vz = vel[3 * i + 2];
    float ux = ang[3 * i + 1] * c.radius, uy = -ang[3 * i] * c.radius;  // surface speed from spin
    float rwz = ang[3 * i + 2] * c.radius;
    float t = 0.0f;
    bool hit = px >= 0.0f;
    const float slip_dv = c.friction * kGravity * kDt;
    for (int s = 0; s < kSteps && !hit; ++s) {
        const bool ground = pz <= c.radius + 1e-3f && fabsf(vz) < 0.3f;
        const float speed = sqrtf(vx * vx + vy * vy + vz * vz);
        const float cd = 0.2f + 0.25f / (1.0f + expf(speed - 12.0f));
        const float keep = 1.0f - kDt * c.air * cd * speed;
        const float surface = sqrtf(ux * ux + uy * uy + rwz * rwz);
        const float m = kDt * c.air * fminf(kMagnusMax * speed / fmaxf(surface, 1e-3f), 1.0f);
        const float ox = vx, oy = vy, oz = vz;
        vx = ox * keep + m * (ux * oz - rwz * oy);
        vy = oy * keep + m * (rwz * ox + uy * oz);
        vz = ground ? 0.0f : oz * keep - kDt * kGravity - m * (uy * oy + ux * ox);
        if (ground) {  // curl pushes a ball on the ground sideways without spinning it up first, and its sidespin fades
            ux -= m * rwz * oy;
            uy += m * rwz * ox;
            rwz = copysignf(fmaxf(fabsf(rwz) - kSpinDecel * kDt * c.radius, 0.0f), rwz);
        }
        const bool bounce = !ground && pz + kDt * vz < c.radius && vz < 0.0f;
        if (ground || bounce) {
            const float grip = ground ? slip_dv : -c.friction * (1.0f + c.restitution) * vz;
            const float sx = vx - ux, sy = vy - uy;
            const float slip = sqrtf(sx * sx + sy * sy);
            const float k = fminf(grip, slip * 0.4f) / fmaxf(slip, 1e-6f);
            const float roll = ground ? fmaxf(1.0f - c.roll * kDt / fmaxf(speed, 1e-3f), 0.0f) : 1.0f;
            vx = (vx - k * sx) * roll;
            vy = (vy - k * sy) * roll;
            ux = (ux + 1.5f * k * sx) * roll;
            uy = (uy + 1.5f * k * sy) * roll;
        }
        const float nx = px + kDt * vx, ny = py + kDt * vy;
        float nz = pz + kDt * vz;
        if (nz < c.radius && vz < 0.0f) vz = -c.restitution * vz;
        nz = fmaxf(nz, c.radius);
        hit = nx >= 0.0f;
        const float f = hit ? -px / fmaxf(nx - px, 1e-9f) : 1.0f;
        px = nx;
        py += f * (ny - py);
        pz += f * (nz - pz);
        t += f * kDt;
    }
    out_y[i] = py;
    out_z[i] = pz;
    out_t[i] = t;
    out_hit[i] = hit;
}
}  // namespace

void flight_launch(const float* pos, const float* vel, const float* ang, int n, FlightParams c, float* y, float* z,
                   float* t, bool* hit, cudaStream_t stream) {
    flight<<<(n + 255) / 256, 256, 0, stream>>>(pos, vel, ang, n, c, y, z, t, hit);
}
