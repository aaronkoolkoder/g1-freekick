"""Reward for moving like the reference kick, batched PyTorch in the style of g1fk/core.py."""
import math

import torch

TRACKING = {"track_joints": 2.0, "track_feet": 1.5, "track_tilt": 0.5, "track_heading": 0.5}  # per second
JOINT_SCALE, FOOT_SCALE, TILT_SCALE, YAW_SCALE = 0.35, 0.15, 0.25, 0.4  # rad, m, unit vector, rad
WAIT = 1.6  # s, latest time of the kick that still earns style
FOLLOW = 0.9  # s after contact in which the follow-through replaces the "feet together" rewards
CONTACT_AT = 0.56  # s on the episode clock at which the reference meets the ball
PATH_WEIGHT, PATH_SCALE = 2.0, 0.20  # run-up only: pelvis on the recorded path to the ball, per second and m
# The kicking foot on its own, as a robot that skipped the whole swing kept 90% of the rewards above. Per second, inside SWING.
SWING = (-0.35, 0.45)  # s relative to contact: back-swing to the top of the follow-through
SWING_WEIGHTS, SWING_POS, SWING_VEL = (4.0, 4.0), 0.20, 2.0  # place and velocity; m, m/s
AIM_FREE = 0.10  # s around contact in which the kicking leg is mostly free, so that aiming wins over style
RIGHT_LEG = slice(6, 12)
STYLE = [1.0] * 12 + [1.5] + [0.6] * 10  # legs, waist, arms


def rotate_inverse(q, v):
    w, u = q[..., :1], -q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


class Reference:
    def __init__(self, data, device="cpu", contact_at=CONTACT_AT):
        self.t0, self.contact_at = float(data["t"][0]), contact_at
        self.dt = float(data["t"][1] - data["t"][0])
        self.data = {k: torch.as_tensor(data[k], dtype=torch.float32, device=device) for k in ("q", "gravity", "yaw", "feet", "path", "quat", "dq", "vel", "ang") if k in data}
        self.n = len(data["t"])
        if "path" in self.data:  # right foot relative to the ball's spot, x towards the target
            d = self.data
            back = d["quat"] / d["quat"].norm(dim=-1, keepdim=True) * torch.tensor([1.0, -1.0, -1.0, -1.0], device=device)
            d["swing"] = d["path"] + rotate_inverse(back, d["feet"][:, 1])
            d["swing_vel"] = torch.gradient(d["swing"], spacing=self.dt, dim=0)[0]
        # With a run-up the clock never stops. Waiting at contact for the ball let the robot freeze beside it, earn style
        # for a second and only then tap it.
        self.waits = "path" not in self.data

    def phase(self, time, kick_time, kicked):
        """Seconds relative to contact. Before the kick the clock stops at contact and waits for the ball."""
        if not self.waits:
            return time - self.contact_at
        return torch.where(kicked, time - kick_time, (time - self.contact_at).clamp_max(0.0))

    def at(self, phase):
        x = ((phase - self.t0) / self.dt).clamp(0.0, self.n - 1.0)
        i = x.long().clamp_max(self.n - 2)
        w = x - i
        mix = lambda a: a[i] + w.view(-1, *[1] * (a.dim() - 1)) * (a[i + 1] - a[i])
        return {k: mix(v) for k, v in self.data.items()}


def tracking_rewards(s, ref, weights, dt, leg_free=0.8):
    """s: q (N, 23), base_pos, base_quat (wxyz), gravity (N, 3), foot_pos (N, 2, 3), shot_yaw, time, kick_time, kicked.

    shot_yaw is the world direction from the ball's start to the target. Returns the total and the (N, 4) terms.
    """
    phase = ref.phase(s["time"], s["kick_time"], s["kicked"])
    r = ref.at(phase)
    free = leg_free * torch.exp(-(phase / AIM_FREE) ** 2)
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
    if ref.waits:
        terms = terms * (s["kicked"] | (s["time"] < WAIT))[:, None]
    return terms.sum(-1), terms


def turn(yaw, v):
    """Rotate world vectors (N, 3) about the vertical axis."""
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]), -1)


def start_state(ref, phase, spot, shot_yaw):
    """World pose and velocity of the reference at `phase`, for a ball at spot (N, 3) shot in direction shot_yaw."""
    r = ref.at(phase)
    half = torch.stack(((shot_yaw / 2).cos(), 0 * shot_yaw, 0 * shot_yaw, (shot_yaw / 2).sin()), -1)
    pos = turn(shot_yaw, r["path"])
    pos[:, :2] += spot[:, :2]
    q = r["quat"] / r["quat"].norm(dim=-1, keepdim=True)
    w, z = half[:, :1], half[:, 3:]
    quat = torch.cat((w * q[:, :1] - z * q[:, 3:], w * q[:, 1:2] - z * q[:, 2:3], w * q[:, 2:3] + z * q[:, 1:2],
                      w * q[:, 3:] + z * q[:, :1]), -1)
    return dict(pos=pos, quat=quat, q=r["q"], dq=r["dq"], vel=turn(shot_yaw, r["vel"]), ang=turn(shot_yaw, r["ang"]))


def path_reward(s, ref, spot, dt):
    """Pelvis close to the recorded path, on the same clock as tracking_rewards. spot is where the ball lay. Returns (reward, distance in m)."""
    phase = ref.phase(s["time"], s["kick_time"], s["kicked"])
    want = turn(s["shot_yaw"], ref.at(phase)["path"])[:, :2] + spot[:, :2]
    err = ((s["base_pos"][:, :2] - want) ** 2).sum(-1)
    return PATH_WEIGHT * dt * torch.exp(-err / PATH_SCALE**2), err.sqrt()


def swing_reward(s, ref, spot, dt):
    """Kicking foot at the recorded place with the recorded velocity. s also needs foot_vel. Returns (reward, distance in m, 0 outside SWING)."""
    phase = ref.phase(s["time"], s["kick_time"], s["kicked"])
    r = ref.at(phase)
    on = ((phase >= SWING[0]) & (phase <= SWING[1])).float()
    gap = (s["foot_pos"][:, 1] - turn(s["shot_yaw"], r["swing"]) - spot * torch.tensor([1.0, 1.0, 0.0], device=spot.device)).norm(dim=-1)
    slip = (s["foot_vel"][:, 1] - turn(s["shot_yaw"], r["swing_vel"])).norm(dim=-1)
    place, speed = torch.exp(-(gap / SWING_POS) ** 2), torch.exp(-(slip / SWING_VEL) ** 2)
    return on * dt * (SWING_WEIGHTS[0] * place + SWING_WEIGHTS[1] * speed), on * gap


# Shooting technique around contact. Skilled players lean back 13 degrees for low and 17 for high shots (Prassas et al. 1990);
# the recording leans back 14 and falls further back right after it. The chest further over the ball is asked for here.
LEAN_LOW, LEAN_HIGH, LEAN_SCALE = math.radians(-3), math.radians(-12), math.radians(9)  # towards the target, forward positive
PLANT_BEHIND, PLANT_SCALE = 0.10, 0.07  # m, ankle of the standing foot behind the ball's centre: its toes level with the ball
TECHNIQUE_AT = 0.08  # s before and after contact is due
TECHNIQUE_WEIGHTS = (50.0, 20.0)  # lean and standing foot, per second


def lean(quat, shot_yaw):
    """Angle in rad by which the trunk leans towards the target, from the pelvis' orientation (the G1 can only turn its waist)."""
    w, x, y, z = quat.unbind(-1)
    ahead = 2 * (x * z + w * y) * shot_yaw.cos() + 2 * (y * z - w * x) * shot_yaw.sin()
    return torch.atan2(ahead, 1 - 2 * (x * x + y * y))


def plant_behind(foot_pos, spot, shot_yaw):
    """How far the left ankle stands behind the ball's spot, along the shot, in m."""
    d = spot[:, :2] - foot_pos[:, 0, :2]
    return d[:, 0] * shot_yaw.cos() + d[:, 1] * shot_yaw.sin()


def technique_reward(s, ref, spot, high, dt):
    """Chest over the ball and the standing foot beside it while the ball is struck. high marks shots at a top corner."""
    phase = ref.phase(s["time"], s["kick_time"], s["kicked"])
    on = (phase.abs() <= TECHNIQUE_AT).float() * dt
    want = torch.where(high, LEAN_HIGH, LEAN_LOW)
    body = torch.exp(-((lean(s["base_quat"], s["shot_yaw"]) - want) / LEAN_SCALE) ** 2)
    foot = torch.exp(-((plant_behind(s["foot_pos"], spot, s["shot_yaw"]) - PLANT_BEHIND) / PLANT_SCALE) ** 2)
    return on * (TECHNIQUE_WEIGHTS[0] * body + TECHNIQUE_WEIGHTS[1] * foot)
