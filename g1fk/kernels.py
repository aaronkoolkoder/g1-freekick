"""CUDA kernels with the same call signatures as the PyTorch versions in core.py."""
import torch

try:
    from . import _C
except ImportError as e:
    raise ImportError("build the kernels first: python setup.py build_ext --inplace") from e

_REWARD_INPUTS = ("base_pos", "base_vel", "gravity", "q", "dq", "default_q", "q_lo", "q_hi", "torque", "action",
                  "last_action", "foot_pos", "foot_vel", "ball_pos", "target", "time", "cross_err", "shot_speed",
                  "aim_dy", "aim_dz", "inside", "sidespin", "ready", "backswing", "last_dq", "dq_max")
_REWARD_FLAGS = ("kicked", "shot", "scored", "body_touch", "fell")


def compute_rewards(s, weights, dt):
    total, terms = _C.compute_rewards([s[k] for k in _REWARD_INPUTS] + [weights], [s[k] for k in _REWARD_FLAGS], dt)
    return total, terms


def compute_obs(base_pos, base_quat, base_ang, q, dq, default_q, last_action, ball_pos, ball_vel, foot_pos, target,
                time_left, kicked):
    return _C.compute_obs([base_pos, base_quat, base_ang, q, dq, default_q, last_action, ball_pos, ball_vel,
                           foot_pos, target, time_left], kicked)


def predict_crossing(pos, vel, ang, air_over_mass=0.05304, restitution=0.58, friction=0.6, roll_decel=0.81,
                     radius=0.11):
    return _C.predict_crossing(pos, vel, ang, air_over_mass, restitution, friction, roll_decel, radius)


class FusedPolicy:
    """The actor's deterministic forward pass in one kernel launch."""

    def __init__(self, actor, fp16=False):
        self.fp16 = fp16
        norm = actor.obs_normalizer
        self.mean = norm._mean.flatten().float().clone()
        self.inv_std = 1.0 / (norm._std.flatten().float() + norm.eps)
        layers = [m for m in actor.mlp if isinstance(m, torch.nn.Linear)]
        self.w = [m.weight.detach().float().clone() for m in layers]
        self.b = [m.bias.detach().float().clone() for m in layers]
        if fp16:  # pad to multiples of 16 and replicate the bias across a tile
            up = lambda x: (x + 15) // 16 * 16
            pad = lambda t, r, c: torch.nn.functional.pad(t, (0, c - t.shape[1], 0, r - t.shape[0]))
            self.b = [pad(b[:, None].expand(-1, 16), up(len(b)), 16).contiguous() for b in self.b]
            self.w = [pad(w, up(w.shape[0]), up(w.shape[1])).half().contiguous() for w in self.w]

    def __call__(self, obs):
        return _C.policy(obs, self.mean, self.inv_std, self.w, self.b, self.fp16)
