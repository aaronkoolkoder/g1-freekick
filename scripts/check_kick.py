"""Is the kick physically plausible? Foot and ball speed at contact, joint speeds against Unitree's limits, torque use."""
import sys

import torch

import genesis as gs

gs.init(backend=gs.gpu, precision="32", logging_level="error", performance_mode=True, seed=5)
from g1fk.env import FreeKickEnv, fast_ops
from g1fk.policy import load_actor
from g1fk.scene import JOINT_NAMES

VEL = dict(hip_pitch=32, hip_roll=20, hip_yaw=32, knee=20, ankle_pitch=37, ankle_roll=37, waist_yaw=32,
           shoulder_pitch=37, shoulder_roll=37, shoulder_yaw=37, elbow=37, wrist_roll=37)
n = 512
env = FreeKickEnv(n, dict(level=1.0), dict(split_substeps=True, randomizable=False), fast_ops)
env.auto_reset = False
actor = load_actor(sys.argv[1], env)
z = lambda *s: torch.zeros(n, *s, device=gs.device)
peak_q, peak_t, foot, over, count = z(23), z(23), z(), z(23), 0


def sub():
    global peak_q, peak_t, over, count
    v = env.robot.get_dofs_velocity(env.k.motor_idx).abs()
    peak_q = torch.maximum(peak_q, v)
    peak_t = torch.maximum(peak_t, env.robot.get_dofs_control_force(env.k.motor_idx).abs())
    over += v > lim
    count += 1
    f = env.robot.get_links_vel(env.feet_idx).norm(dim=-1).amax(-1)
    foot[:] = torch.where(env.kicked, foot, torch.maximum(foot, f))


lim = torch.tensor([VEL[j.replace("left_", "").replace("right_", "").replace("_joint", "")] for j in JOINT_NAMES], device=gs.device).float()
env.k.on_substep = sub
obs = env.get_observations()
with torch.inference_mode():
    for _ in range(200):
        obs = env.step(actor(obs))[0]
print(f"foot speed before contact {foot.mean():.1f} m/s, ball peak {env.max_speed.mean():.1f}, ratio {(env.max_speed / foot).mean():.2f}")
print(f"kick at {env.kick_step.float().mean() * 0.02:.2f} s, goal {env.goal.float().mean():.3f}, body touch {env.touched_body.float().mean():.3f}, ball height at line {env.cross_yz[env.goal, 1].mean():.2f} m")
for i, j in enumerate(JOINT_NAMES):
    if peak_q[:, i].mean() > 0.6 * lim[i] or peak_t[:, i].mean() > 0.9 * env.k.torque_limit[i]:
        print(f"{j:28s} peak {peak_q[:, i].mean():5.1f} rad/s (limit {lim[i]:.0f})  over limit {100 * over[:, i].mean() / count:.2f}% of time  peak torque {peak_t[:, i].mean():5.1f}/{env.k.torque_limit[i]:.0f}")
