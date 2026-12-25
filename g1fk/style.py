"""Reward for moving like the reference kick, batched PyTorch in the style of g1fk/core.py."""
import math

import torch

TRACKING = {"track_joints": 2.0, "track_feet": 1.5, "track_tilt": 0.5, "track_heading": 0.5}  # per second
JOINT_SCALE, FOOT_SCALE, TILT_SCALE, YAW_SCALE = 0.35, 0.15, 0.25, 0.4  # rad, m, unit vector, rad
WAIT = 1.6  # s, latest time of the kick that still earns style
FOLLOW = 0.9  # s after contact in which the follow-through replaces the "feet together" rewards
AIM_FREE = 0.10  # s around contact in which the kicking leg is mostly free, so that aiming wins over style
RIGHT_LEG = slice(6, 12)
STYLE = [1.0] * 12 + [1.5] + [0.6] * 10  # legs, waist, arms


def rotate_inverse(q, v):
    w, u = q[..., :1], -q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


class Reference:
    def __init__(self, data, device="cpu", contact_at=0.56):
        self.t0, self.contact_at = float(data["t"][0]), contact_at
        self.dt = float(data["t"][1] - data["t"][0])
        self.data = {k: torch.as_tensor(data[k], dtype=torch.float32, device=device) for k in ("q", "gravity", "yaw", "feet")}
        self.n = len(data["t"])

    def phase(self, time, kick_time, kicked):
        """Seconds relative to contact. Before the kick the clock stops at contact and waits for the ball."""
        return torch.where(kicked, time - kick_time, (time - self.contact_at).clamp_max(0.0))

    def at(self, phase):
        x = ((phase - self.t0) / self.dt).clamp(0.0, self.n - 1.0)
        i = x.long().clamp_max(self.n - 2)
        w = x - i
        mix = lambda a: a[i] + w.view(-1, *[1] * (a.dim() - 1)) * (a[i + 1] - a[i])
        return {k: mix(v) for k, v in self.data.items()}


def tracking_rewards(s, ref, weights, dt):
    """s: q (N, 23), base_pos, base_quat (wxyz), gravity (N, 3), foot_pos (N, 2, 3), shot_yaw, time, kick_time, kicked.

    shot_yaw is the world direction from the ball's start to the target. Returns the total and the (N, 4) terms.
    """
    phase = ref.phase(s["time"], s["kick_time"], s["kicked"])
    r = ref.at(phase)
    free = 0.8 * torch.exp(-(phase / AIM_FREE) ** 2)
    w = torch.tensor(STYLE, device=phase.device).repeat(len(phase), 1)
    w[:, RIGHT_LEG] *= (1.0 - free)[:, None]
    joints = (w * (s["q"] - r["q"]) ** 2).sum(-1) / w.sum(-1)

    q = s["base_quat"]
    feet = rotate_inverse(q[:, None].expand(-1, 2, -1), s["foot_pos"] - s["base_pos"][:, None])
    foot_w = torch.stack((torch.ones_like(free), 1.0 - free), -1)
    foot_err = (foot_w * ((feet - r["feet"]) ** 2).sum(-1)).sum(-1) / foot_w.sum(-1)

    tilt = ((s["gravity"] - r["gravity"]) ** 2).sum(-1)
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    turn = torch.remainder(yaw - s["shot_yaw"] - r["yaw"] + math.pi, 2 * math.pi) - math.pi
    terms = torch.stack((torch.exp(-joints / JOINT_SCALE**2), torch.exp(-foot_err / FOOT_SCALE**2),
                         torch.exp(-tilt / TILT_SCALE**2), torch.exp(-(turn / YAW_SCALE) ** 2)), -1) * weights * dt
    # The reference ends in the standing pose, which stays the goal. Waiting forever instead of kicking earns nothing.
    terms = terms * (s["kicked"] | (s["time"] < WAIT))[:, None]
    return terms.sum(-1), terms
