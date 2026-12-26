"""Is the kick physically plausible? Boot-ball impact, motor torque against speed, sliding, and finer physics steps.

    python scripts/check_physics.py POLICY [--runup REFERENCE] [--substeps 4 8 16]
"""
import argparse

import torch

import genesis as gs

p = argparse.ArgumentParser()
p.add_argument("policy")
p.add_argument("--runup")
p.add_argument("--substeps", type=int, default=4)
p.add_argument("--n", type=int, default=512)
a = p.parse_args()
gs.init(backend=gs.gpu, precision="32", logging_level="error", performance_mode=True, seed=5)
from g1fk.env import FreeKickEnv, fast_ops
from g1fk.policy import load_actor
from g1fk.scene import CONTROL_DT, JOINT_NAMES

env = FreeKickEnv(a.n, dict(level=1.0, loft=1.0, style=a.runup, runup=bool(a.runup), full_share=1.0),
                  dict(split_substeps=True, randomizable=False, substeps=a.substeps), fast_ops)
env.auto_reset = False
actor = load_actor(a.policy, env)
env.reset()
k, dt = env.k, CONTROL_DT / a.substeps
foot = k.robot.get_link("right_ankle_roll_link")
rec = {n: [] for n in ("bv", "bp", "fp", "fv", "fw", "tq", "dq", "lp")}
left = k.robot.get_link("left_ankle_roll_link")


def record():
    for n, v in (("bv", k.ball.get_vel()), ("bp", k.ball.get_pos()), ("fp", foot.get_pos()), ("fv", foot.get_vel()), ("fw", foot.get_ang()),
                 ("tq", k.robot.get_dofs_control_force(k.motor_idx)), ("dq", k.robot.get_dofs_velocity(k.motor_idx)), ("lp", left.get_pos())):
        rec[n].append(v.clone())


k.on_substep = record
obs = env.get_observations()
with torch.inference_mode():
    for _ in range(env.lead + 100):
        obs = env.step(actor(obs))[0]
k.on_substep = None
with torch.inference_mode():  # shots from far away need longer to arrive
    for _ in range(env.max_episode_length - env.lead - 101):
        obs = env.step(actor(obs))[0]
r = {n: torch.stack(v) for n, v in rec.items()}  # (time, env, ...)
speed = r["bv"].norm(dim=-1)
T = len(speed)
acc = torch.cat((torch.zeros_like(r["bv"][:1]), r["bv"][1:] - r["bv"][:-1])).norm(dim=-1) / dt
first = (speed > 0.3).float().argmax(0).clamp(8, T - 120)
e = torch.arange(a.n, device=gs.device)
at = lambda x, i: x[i, e]
window = torch.stack([at(acc, first + i) for i in range(int(0.06 / dt))])
touching = (window > 60).float()
length = touching.cumprod(0).sum(0) * dt * 1000
before = first - 2
point = at(r["bp"], before) - at(r["fp"], before)
boot = at(r["fv"], before) + torch.cross(at(r["fw"], before), point, dim=-1)
out = at(r["bv"], first + int(0.06 / dt))
boot_speed, out_speed = boot.norm(dim=-1), out.norm(dim=-1)
q = lambda x: " / ".join(f"{v:.2f}" for v in torch.quantile(x.float(), torch.tensor([0.05, 0.5, 0.95], device=x.device)).tolist())
print(f"== substeps {a.substeps}: goals {100 * env.goal.float().mean():.1f}%  (5% / median / 95% below)")
print("boot speed before contact m/s", q(boot_speed))
print("ball speed after contact m/s ", q(out_speed))
print("ball speed / boot speed      ", q(out_speed / boot_speed.clamp_min(0.1)))
print("contact time ms              ", q(length))
gap = torch.stack([(at(r["bp"], first + i) - at(r["fp"], first + i)).norm(dim=-1) for i in range(int(0.04 / dt))])
print("closest ankle-ball centre cm ", q(100 * gap.min(0).values))
lim, vmax = k.torque_limit, k.speed_limit
until = (torch.arange(T, device=gs.device)[:, None] < first + int(0.3 / dt))
frac_t, frac_v = r["tq"].abs() / lim, r["dq"].abs() / vmax
drive = (r["tq"] * r["dq"]) > 0
print("joints beyond their top speed, share of kicks:", round(((frac_v > 1).any(-1) & until).any(0).float().mean().item(), 3))
# A motor's usable torque falls towards zero at its top speed: full below half of it, then linear.
room = ((1 - frac_v) / 0.5).clamp(0, 1)
excess = ((frac_t - room) * drive).clamp_min(0) * until[..., None]
worst = excess.amax(0)
print("torque beyond a falling torque-speed curve: share of time with any joint", round((excess.amax(-1) > 0.05).float().sum().item() / until.sum().item(), 3))
for i in worst.mean(0).argsort(descending=True)[:5].tolist():
    print(f"   {JOINT_NAMES[i]:28s} mean of worst excess {worst[:, i].mean():.2f} of its limit, top speed used {100 * (frac_v[..., i] * until).amax(0).mean():.0f}%, torque {100 * (frac_t[..., i] * until).amax(0).mean():.0f}%")
down = r["lp"][..., 2] < r["lp"][..., 2].amin(0) + 0.015
step = torch.cat((torch.zeros_like(r["lp"][:1, :, :2]), r["lp"][1:, :, :2] - r["lp"][:-1, :, :2])).norm(dim=-1)
i = torch.arange(T, device=gs.device)[:, None]
print("standing foot slides cm: before contact", q(100 * (step * down * (i < first)).sum(0)), " after", q(100 * (step * down * (i >= first)).sum(0)))
power = (r["tq"] * r["dq"]).clamp_min(0).sum(-1)
print("peak total motor power W", q((power * until).amax(0)))
