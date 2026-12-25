"""PPO update recorded once as a CUDA Graph and replayed for every minibatch.

Same algorithm as rsl_rl's PPO.update for feed-forward Gaussian policies on one GPU. What differs is the execution:
observations are normalised once per update, a minibatch is one gather, the adaptive learning rate stays on the GPU,
and forward, backward, clipping and Adam replay as one graph without Python in between. With fp16 the network layers
run in half precision on the tensor cores; parameters, losses and Adam stay in FP32. Actor and critic have their own
loss scale, because the critic's gradients are far larger: one shared scale overflowed on every real minibatch.
"""
import math

import torch
from rsl_rl.algorithms import PPO

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


class GraphPPO(PPO):
    fp16 = False
    first_scales = (2.0**10, 2.0**4)  # actor, critic; adapted on the GPU from there
    grow_after = 400  # good minibatches before a scale is doubled again

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        assert self.schedule == "adaptive" and self.use_clipped_value_loss and self.actor.distribution.std_type == "scalar"
        assert not (self.rnd or self.symmetry or self.is_multi_gpu or self.normalize_advantage_per_mini_batch)
        self._lr = torch.tensor(float(self.learning_rate), device=self.device)
        self.optimizer = torch.optim.Adam(self.optimizer.param_groups[0]["params"], lr=self._lr, fused=True, capturable=True)
        self._graph = None

    def load(self, *args, **kw):
        out = super().load(*args, **kw)
        for g in self.optimizer.param_groups:
            self._lr.fill_(float(g["lr"]))
            g.update(lr=self._lr, fused=True, capturable=True, foreach=None)
        for s in self.optimizer.state.values():
            s["step"] = torch.as_tensor(s["step"], dtype=torch.float32, device=self.device).clone()
        self._graph = None  # the recorded graph points at the old optimizer state
        return out

    def save(self):
        out = super().save()
        for g in out["optimizer_state_dict"]["param_groups"]:
            g["lr"] = float(g["lr"])  # keeps checkpoints readable by the original PPO
        return out

    def _minibatch(self):
        a_obs, c_obs, act, old_mean, old_std, old_v, ret, adv, old_logp = self._batch.split(self._sizes, dim=1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16, cache_enabled=False):
            mean = self.actor.mlp(a_obs)
            value = self.critic.mlp(c_obs)
        mean, value = mean.float(), value.float()
        lo, hi = self.actor.distribution.std_range
        std = self.actor.distribution.std_param.clamp(lo, hi).expand_as(mean)
        logp = (-0.5 * ((act - mean) / std) ** 2 - std.log() - LOG_SQRT_2PI).sum(-1, keepdim=True)
        entropy = (0.5 + LOG_SQRT_2PI + std.log()).sum(-1)
        with torch.no_grad():
            kl = ((old_std / std) ** 2 + ((old_mean - mean) / std) ** 2 - 1 - 2 * (old_std / std).log()).mul(0.5).sum(-1).mean()
            # The policy has not moved before the first minibatch. Its KL is 0 in FP32, but rounding makes it slightly
            # positive in FP16, which would raise the learning rate once per update for no reason.
            kl = torch.where(self._first, 0.0, kl)
            lr = self._lr
            down, up = (lr / 1.5).clamp_min(1e-5), (lr * 1.5).clamp_max(1e-2)
            lr.copy_(torch.where(kl > 2 * self.desired_kl, down, torch.where((kl < 0.5 * self.desired_kl) & (kl > 0), up, lr)))
        ratio = (logp - old_logp).exp()
        surrogate = torch.max(-adv * ratio, -adv * ratio.clamp(1 - self.clip_param, 1 + self.clip_param)).mean()
        clipped = old_v + (value - old_v).clamp(-self.clip_param, self.clip_param)
        value_loss = torch.max((value - ret) ** 2, (clipped - ret) ** 2).mean()
        # The two networks share no weights, so scaling their losses separately only scales their own gradients.
        scales = self._scales if self.fp16 else torch.ones_like(self._scales)
        loss = (surrogate - self.entropy_coef * entropy.mean()) * scales[0] + self.value_loss_coef * value_loss * scales[1]
        params = self.optimizer.param_groups[0]["params"]
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for prm, g in zip(params, grads):
                prm.grad.copy_(g)
            if self.fp16:
                for j, net in enumerate((self.actor, self.critic)):
                    grads = [prm.grad for prm in net.parameters()]
                    ok = torch.stack([g.isfinite().all() for g in grads]).all()
                    for g in grads:  # an overflow cancels this network's gradient for this minibatch
                        g.copy_(torch.where(ok, g / scales[j], 0.0))
                    self._skipped[j] += ~ok
                    good = torch.where(ok, self._good[j] + 1, 0.0)
                    grow = good >= self.grow_after
                    factor = torch.where(ok, torch.where(grow, 2.0, 1.0), 0.25)
                    self._scales[j] = (self._scales[j] * factor).clamp(2.0**-10, 2.0**16)
                    self._good[j] = torch.where(grow, 0.0, good)
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm, foreach=True)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm, foreach=True)
        self.optimizer.step()
        self._sums += torch.stack((value_loss.detach(), surrogate.detach(), -entropy.mean().detach()))  # signs as rsl_rl logs them

    def _record(self, width, rows):
        """Allocate the static buffers, let Adam create its state, then record one minibatch."""
        self._batch = torch.zeros(rows, width, device=self.device)
        self._sums = torch.zeros(3, device=self.device)
        self._skipped = torch.zeros(2, device=self.device)
        self._scales = torch.tensor(self.first_scales, device=self.device)
        self._good = torch.zeros(2, device=self.device)
        self._first = torch.zeros((), dtype=torch.bool, device=self.device)
        params = self.optimizer.param_groups[0]["params"]
        for prm in params:
            prm.grad = torch.zeros_like(prm)
        if not self.optimizer.state:
            self.optimizer.step()  # zero gradients: creates the moments, moves nothing
            for s in self.optimizer.state.values():
                s["step"].zero_()
        # Recording and its dry runs change weights, moments and learning rate, so put them back afterwards.
        live = [*params, self._lr, self._scales, self._good, *(t for s in self.optimizer.state.values() for t in s.values())]
        keep = [t.detach().clone() for t in live]
        for _ in range(2):
            self._minibatch()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._minibatch()
        with torch.no_grad():
            for t, k in zip(live, keep):
                t.copy_(k)

    def update(self):
        st = self.storage
        total = st.num_envs * st.num_transitions_per_env
        assert total % self.num_mini_batches == 0
        rows = total // self.num_mini_batches
        flat = lambda t: t.flatten(0, 1)
        obs = st.observations.flatten(0, 1)
        with torch.no_grad():
            parts = [self.actor.get_latent(obs), self.critic.get_latent(obs), flat(st.actions),
                     *(flat(p) for p in st.distribution_params), flat(st.values), flat(st.returns), flat(st.advantages),
                     flat(st.actions_log_prob).reshape(total, 1)]
            self._sizes = [p.shape[1] for p in parts]
            data = torch.cat(parts, dim=1)
        if self._graph is None:
            self._record(data.shape[1], rows)
        self._sums.zero_()
        self._skipped.zero_()
        order = torch.randperm(total, device=self.device)
        for epoch in range(self.num_learning_epochs):
            for i in range(self.num_mini_batches):
                torch.index_select(data, 0, order[i * rows:(i + 1) * rows], out=self._batch)
                self._first.fill_(epoch == 0 and i == 0)
                self._graph.replay()
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        n = self.num_learning_epochs * self.num_mini_batches
        host = torch.cat((self._sums / n, self._lr[None], self.actor.distribution.std_param.detach().mean()[None], self._skipped, self._scales)).tolist()
        self.learning_rate = host[3]
        st.clear()
        return (dict(value=host[0], surrogate=host[1], entropy=host[2]),
                {"Optimizer/learning_rate": host[3], "Model/mean_policy_std": host[4], "Optimizer/skipped_actor": host[5], "Optimizer/skipped_critic": host[6],
                 "Optimizer/scale_actor": host[7], "Optimizer/scale_critic": host[8]})
