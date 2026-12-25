// PyTorch bindings. Kernels run on PyTorch's current CUDA stream, so they order correctly with other ops.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "kernels.h"

using torch::Tensor;

static const float* in(const Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat32 && t.is_contiguous(), name,
                " must be a contiguous float32 CUDA tensor");
    return t.data_ptr<float>();
}

static cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream().stream(); }

std::vector<Tensor> predict_crossing(Tensor pos, Tensor vel, Tensor ang, double drag, double restitution,
                                     double friction, double roll, double radius) {
    pos = pos.contiguous(), vel = vel.contiguous(), ang = ang.contiguous();
    const int n = pos.size(0);
    TORCH_CHECK(pos.numel() == 3 * n && vel.numel() == 3 * n && ang.numel() == 3 * n);
    auto y = torch::empty({n}, pos.options()), z = torch::empty_like(y), t = torch::empty_like(y);
    auto hit = torch::empty({n}, pos.options().dtype(torch::kBool));
    if (n)
        flight_launch(in(pos, "pos"), in(vel, "vel"), in(ang, "ang"), n,
                      {float(drag), float(restitution), float(friction), float(roll), float(radius)},
                      y.data_ptr<float>(), z.data_ptr<float>(), t.data_ptr<float>(), hit.data_ptr<bool>(), stream());
    return {y, z, t, hit};
}

Tensor policy(Tensor obs, Tensor mean, Tensor inv_std, std::vector<Tensor> w, std::vector<Tensor> b, bool fp16) {
    obs = obs.contiguous();
    TORCH_CHECK(obs.size(1) == 90 && w.size() == 4 && b.size() == 4);
    const int n = obs.size(0);
    auto act = torch::empty({n, 23}, obs.options());
    if (!n) return act;
    // Weights are padded to these sizes (policy.cu), the FP16 bias is repeated for a tile of 16 robots.
    const int64_t rows[4] = {512, 256, 128, 32}, cols[4] = {96, 512, 256, 128};
    TORCH_CHECK(mean.numel() == 90 && inv_std.numel() == 90);
    for (int i = 0; i < 4; ++i)
        TORCH_CHECK(w[i].numel() == rows[i] * cols[i] && b[i].numel() == rows[i] * (fp16 ? 16 : 1), "wrong size for layer ", i);
    auto fill = [&](auto& p) {
        using T = std::remove_const_t<std::remove_pointer_t<std::remove_reference_t<decltype(p.w[0])>>>;
        p.mean = in(mean, "mean");
        p.inv_std = in(inv_std, "inv_std");
        for (int i = 0; i < 4; ++i) {
            TORCH_CHECK(w[i].is_cuda() && w[i].is_contiguous() &&
                        w[i].scalar_type() == (fp16 ? torch::kFloat16 : torch::kFloat32));
            p.w[i] = static_cast<const T*>(w[i].data_ptr());
            p.b[i] = in(b[i], "bias");
        }
    };
    if (fp16) {
        PolicyWeights<half> p;
        fill(p);
        policy16_launch(p, in(obs, "obs"), n, act.data_ptr<float>(), stream());
    } else {
        PolicyWeights<float> p;
        fill(p);
        policy32_launch(p, in(obs, "obs"), n, act.data_ptr<float>(), stream());
    }
    return act;
}

// Tensors in the order of the ObsInputs fields.
Tensor compute_obs(std::vector<Tensor> t, Tensor kicked) {
    TORCH_CHECK(t.size() == 12);
    const int n = t[0].size(0);
    const int64_t want[12] = {3, 4, 3, kJoints, kJoints, 0, kJoints, 3, 3, 6, 2, 1};
    const float* p[12];
    for (int i = 0; i < 12; ++i) {
        TORCH_CHECK(t[i].numel() == (i == 5 ? kJoints : n * want[i]), "wrong size for observation input ", i);
        t[i] = t[i].contiguous();
        p[i] = in(t[i], "observation input");
    }
    TORCH_CHECK(kicked.scalar_type() == torch::kBool && kicked.is_contiguous() && kicked.numel() == n);
    auto out = torch::empty({n, kObs}, t[0].options());
    observation_launch({p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11],
                        kicked.data_ptr<bool>()}, n, out.data_ptr<float>(), stream());
    return out;
}

// Tensors in the order of the RewardInputs fields.
std::vector<Tensor> compute_rewards(std::vector<Tensor> t, std::vector<Tensor> flags, double dt) {
    constexpr int J = kJoints;
    // Elements per robot; a negative value means the tensor is shared by all robots.
    const int64_t want[27] = {3, 3, 3, J, J, -J, -J, -J, J, J, J, 6, 6, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, J, -J, -kRewards};
    TORCH_CHECK(t.size() == 27 && flags.size() == 5);
    const int n = t[0].size(0);
    const float* p[27];
    const bool* f[5];
    for (int i = 0; i < 27; ++i) {
        TORCH_CHECK(t[i].numel() == (want[i] < 0 ? -want[i] : n * want[i]), "wrong size for reward input ", i);
        t[i] = t[i].contiguous();
        p[i] = in(t[i], "reward input");
    }
    for (int i = 0; i < 5; ++i) {
        TORCH_CHECK(flags[i].scalar_type() == torch::kBool && flags[i].is_contiguous() && flags[i].numel() == n);
        f[i] = flags[i].data_ptr<bool>();
    }
    auto total = torch::empty({n}, t[0].options()), terms = torch::empty({n, kRewards}, t[0].options());
    reward_launch({p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13], p[14],
                   p[15], p[16], p[17], p[18], p[19], p[20], p[21], p[22], p[23], p[24], p[25], p[26], f[0], f[1], f[2], f[3], f[4]},
                  n, float(dt), total.data_ptr<float>(), terms.data_ptr<float>(), stream());
    return {total, terms};
}

PYBIND11_MODULE(_C, m) {
    m.def("predict_crossing", &predict_crossing);
    m.def("compute_obs", &compute_obs);
    m.def("compute_rewards", &compute_rewards);
    m.def("policy", &policy);
}
