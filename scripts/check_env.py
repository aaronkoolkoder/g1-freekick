"""Sanity checks on the environment: finite tensors, reset geometry, zero-action standing time, scripted ball push."""
import time

import torch

import genesis as gs

gs.init(backend=gs.gpu, precision="32", logging_level="error", performance_mode=True, seed=0)
from g1fk import core
from g1fk.env import FreeKickEnv, fast_ops

t0 = time.time()
env = FreeKickEnv(512, dict(randomize=True, level=1.0), kernels=fast_ops)
print("build", round(time.time() - t0, 1))
o = env.get_observations()
print("obs", o["policy"].shape, "critic", o["critic"].shape)
rel = o["policy"][:, 75:78]
print("ball in base frame mean/std", rel.mean(0).tolist(), rel.std(0).tolist())
print("dist range", env.spot[:, 0].min().item(), env.spot[:, 0].max().item(), "angle", env.spot[:, 1].rad2deg().aminmax())
z = torch.zeros(512, env.num_actions, device=gs.device)
life, alive = torch.zeros(512, device=gs.device), torch.ones(512, dtype=torch.bool, device=gs.device)
env.auto_reset = False
for i in range(150):
    o, r, d, x = env.step(z)
    alive &= ~env.fell
    life += alive
    if i in (0, 5, 20):
        print(i, "pelvis z", env.base_pos[:, 2].mean().item(), "feet z", env.foot_pos[:, :, 2].mean().item(), "kicked", env.kicked.float().mean().item())
print("zero-action standing time s:", (life * 0.02).mean().item(), "still up", alive.float().mean().item())
env.reset()
env.robot.set_qpos(env.robot.get_qpos() + torch.tensor([-20.0] + [0] * 29, device=gs.device))
aim = torch.stack((-env.ball_pos[:, 0], env.target[:, 0] - env.ball_pos[:, 1]), -1)
v = torch.zeros(512, 6, device=gs.device)
v[:, :2] = 7 * aim / aim.norm(dim=-1, keepdim=True)
env.ball.set_dofs_velocity(v)
env.kicked[:] = True; env.kick_step[:] = 0
tot = torch.zeros(len(core.REWARDS), device=gs.device)
for i in range(198):
    env.prev_ball_vel = env.ball_vel.clone()
    env.step(z)
print("perfect 7 m/s shots -> goal rate", env.goal.float().mean().item(), "cross err", env.cross_err[env.goal].mean().item())
print({k: round(v, 3) for k, v in zip(core.REWARDS, env.episode_sums.mean(0).tolist())})
env.auto_reset = True
env.reset()
t0 = time.time()
for i in range(200):
    o, r, d, x = env.step(torch.randn_like(z))
    assert all(torch.isfinite(t).all() for t in (o["policy"], o["critic"], r)), i
print("random actions ok, steps/s", round(200 * 512 / (time.time() - t0)), {k: round(float(v), 3) for k, v in env.last_log.items()})
