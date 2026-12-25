"""Batched maths of the environment in plain PyTorch.

These are the reference implementations that the CUDA kernels in csrc/ replace and are tested against.
Quaternions are (w, x, y, z). The goal line is x = 0 and shots travel towards +x.
"""
import torch

NUM_JOINTS = 23
OBS_DIM = 90
PRIV_DIM = 16

# Order of the reward terms, shared with the CUDA kernel.
REWARDS = {
    # per-second terms, multiplied by the control step
    "alive": 1.0,
    "upright": 1.0,
    "height": -20.0,
    "approach": 1.0,
    "swing": 1.5,
    "dawdle": -2.0,
    "stance": 1.5,
    "pose": 1.0,
    "action_rate": -0.05,
    "joint_vel": -5e-4,
    "torque": -4e-6,
    "joint_limit": -5.0,
    "foot_slip": -0.2,
    # one-off events
    "shot_speed": 6.0,
    "shot_aim": 10.0,
    "goal": 10.0,
    "accuracy": 5.0,
    "body_touch": -5.0,
    "fall": -15.0,
}
NUM_DENSE = 13

STAND_Z = 0.77
SPEED_REF = 6.0  # m/s, shot speed that earns the full speed reward
AIM_SIGMA = 0.5  # m, on the goal line
DAWDLE_AFTER = 1.2  # s allowed before the ball has to be kicked

GRAVITY = 9.81
FLIGHT_DT = 0.01
FLIGHT_STEPS = 400


def rotate_inverse(q, v):
    """Rotate world vectors v into the frame of unit quaternions q."""
    w, u = q[..., :1], -q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def compute_obs(base_pos, base_quat, base_ang, q, dq, default_q, last_action, ball_pos, ball_vel, foot_pos,
                target, time_left, kicked):
    """Policy input. World-frame quantities enter only relative to the robot, in the robot's own frame.

    base_ang is the world-frame angular velocity, foot_pos is (N, 2, 3) with the right foot second, and target is
    the (y, z) aim point on the goal line.
    """
    n = base_pos.shape[0]
    gravity = torch.zeros_like(base_pos)
    gravity[:, 2] = -1.0
    to_target = torch.stack((-ball_pos[:, 0], target[:, 0] - ball_pos[:, 1], torch.zeros_like(target[:, 0])), -1)
    dist = to_target.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    obs = torch.cat((
        0.25 * rotate_inverse(base_quat, base_ang),
        rotate_inverse(base_quat, gravity),
        q - default_q,
        0.05 * dq,
        last_action,
        rotate_inverse(base_quat, ball_pos - base_pos).clamp(-3.0, 3.0),
        0.2 * rotate_inverse(base_quat, ball_vel),
        rotate_inverse(base_quat, ball_pos - foot_pos[:, 1]).clamp(-3.0, 3.0),
        rotate_inverse(base_quat, to_target / dist),
        0.125 * dist,
        time_left.view(n, 1),
    ), dim=-1)
    return torch.cat((obs, kicked.view(n, 1).to(obs.dtype)), dim=-1).clamp(-10.0, 10.0)


def predict_crossing(pos, vel, ang, drag_over_mass=0.0133, restitution=0.5, friction=0.6, roll_decel=0.38,
                     radius=0.11):
    """Integrate each ball until it reaches the goal line.

    In the air: quadratic drag and gravity. On the ground: a skidding ball is slowed by sliding friction, which also
    spins it up, until it rolls; from then on it decelerates slowly. Bounces have a fixed restitution.
    Returns crossing y, z, time and whether the line was reached. Where it was not, y and z are the final point.
    """
    px, py, pz = pos.unbind(-1)
    vx, vy, vz = vel.unbind(-1)
    ux, uy = ang[:, 1] * radius, -ang[:, 0] * radius  # rolling without slip means (vx, vy) == (ux, uy)
    t = torch.zeros_like(px)
    hit = px >= 0.0
    slip_dv = friction * GRAVITY * FLIGHT_DT
    for _ in range(FLIGHT_STEPS):
        ground = (pz <= radius + 1e-3) & (vz.abs() < 0.3)
        speed = (vx * vx + vy * vy + vz * vz).sqrt()
        keep = 1.0 - FLIGHT_DT * drag_over_mass * speed
        nvx, nvy = vx * keep, vy * keep
        nvz = torch.where(ground, 0.0, vz * keep - FLIGHT_DT * GRAVITY)
        # Ground friction acts against the slip velocity s; a solid sphere stops slipping after dv = 2/7 |s|.
        sx, sy = nvx - ux, nvy - uy
        slip = (sx * sx + sy * sy).sqrt()
        dv = torch.where(ground, torch.minimum(torch.full_like(slip, slip_dv), slip * (2.0 / 7.0)), 0.0)
        k = dv / slip.clamp_min(1e-6)
        nvx, nvy = nvx - k * sx, nvy - k * sy
        nux, nuy = ux + 2.5 * k * sx, uy + 2.5 * k * sy
        roll = torch.where(ground, (1.0 - roll_decel * FLIGHT_DT / speed.clamp_min(1e-3)).clamp_min(0.0), 1.0)
        nvx, nvy, nux, nuy = nvx * roll, nvy * roll, nux * roll, nuy * roll
        nx, ny, nz = px + FLIGHT_DT * nvx, py + FLIGHT_DT * nvy, pz + FLIGHT_DT * nvz
        nvz = torch.where((nz < radius) & (nvz < 0.0), -restitution * nvz, nvz)
        nz = nz.clamp_min(radius)
        cross = ~hit & (nx >= 0.0)
        f = torch.where(cross, -px / (nx - px).clamp_min(1e-9), 1.0)
        go = ~hit
        py, pz = torch.where(go, py + f * (ny - py), py), torch.where(go, pz + f * (nz - pz), pz)
        t = torch.where(go, t + f * FLIGHT_DT, t)
        hit = hit | cross
        px = torch.where(go, nx, px)
        vx, vy, vz, ux, uy = nvx, nvy, nvz, nux, nuy
    return py, pz, t, hit


def compute_rewards(s, weights, dt):
    """All reward terms. s is a dict of batched tensors, weights an (R,) tensor ordered as REWARDS.

    Returns the total and the (N, R) weighted terms.
    """
    ball, feet = s["ball_pos"], s["foot_pos"]
    before = ~s["kicked"]
    after = s["kicked"]
    g = s["gravity"]  # projected gravity in the base frame
    aim = torch.stack((-ball[:, 0], s["target"][:, 0] - ball[:, 1]), -1)
    aim = aim / aim.norm(dim=-1, keepdim=True).clamp_min(1e-3)

    foot_ball = (ball - feet[:, 1]).norm(dim=-1)
    near = torch.exp(-((foot_ball - 0.2).clamp_min(0.0) / 0.2) ** 2)
    swing = (s["foot_vel"][:, 1, :2] * aim).sum(-1)
    tilt = g[:, 0] ** 2 + g[:, 1] ** 2
    pose_err = ((s["q"] - s["default_q"]) ** 2).mean(-1)
    planted = (feet[:, :, 2] < 0.055).to(ball.dtype)
    over = (s["q"] - s["q_hi"]).clamp_min(0.0) + (s["q_lo"] - s["q"]).clamp_min(0.0)
    foot_speed2 = (s["foot_vel"][:, :, :2] ** 2).sum(-1)
    f = ball.dtype

    terms = torch.stack((
        torch.ones_like(foot_ball),
        torch.exp(-tilt / 0.1),
        (STAND_Z - s["base_pos"][:, 2]).clamp_min(0.0) ** 2,
        before.to(f) * near,
        before.to(f) * near * swing.clamp(0.0, 4.0) / 4.0,
        (before & (s["time"] > DAWDLE_AFTER)).to(f),
        after.to(f) * planted.prod(-1) * torch.exp(-(s["base_vel"] ** 2).sum(-1) / 0.25),
        torch.exp(-pose_err / 0.1) * torch.where(after, 1.0, 0.3),
        ((s["action"] - s["last_action"]) ** 2).mean(-1),
        (s["dq"] ** 2).sum(-1),
        (s["torque"] ** 2).sum(-1),
        over.sum(-1),
        (planted * foot_speed2).sum(-1),
        s["shot"].to(f) * (s["shot_speed"] / SPEED_REF).clamp(0.0, 1.0),
        s["shot"].to(f) * torch.exp(-(s["aim_err"] / AIM_SIGMA) ** 2),
        s["scored"].to(f),
        s["scored"].to(f) * torch.exp(-(s["cross_err"] / AIM_SIGMA) ** 2),
        s["body_touch"].to(f),
        s["fell"].to(f),
    ), dim=-1)
    scale = weights.clone()
    scale[:NUM_DENSE] *= dt
    terms = terms * scale
    return terms.sum(-1), terms
