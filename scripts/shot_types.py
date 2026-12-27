"""How the two kinds of shots fly: arched into a top corner and low-driven into a bottom corner.

    python scripts/shot_types.py POLICY --runup assets/motion/runup.npz [--out FILE]

For each distance and kind: goals, goals without a bounce, goals above 1.6 m (is a shot at the top corner really a high one?), launch speed, highest point, and time and speed at the goal line (medians of
the shots that reach it). Time and speed there are what a goalkeeper has to beat.
"""
import argparse
import json

import torch

import genesis as gs

p = argparse.ArgumentParser()
p.add_argument("policy")
p.add_argument("--runup")
p.add_argument("--out")
p.add_argument("--distances", type=float, nargs="*", default=[11, 14, 17, 18.5, 20])
p.add_argument("--num-envs", type=int, default=4000)
a = p.parse_args()
gs.init(backend=gs.gpu, precision="32", logging_level="error", performance_mode=True, seed=77)
from g1fk.env import FreeKickEnv, fast_ops
from g1fk.policy import load_actor

env = FreeKickEnv(a.num_envs, dict(style=a.runup, runup=bool(a.runup), full_share=1.0, level=1.0, loft=1.0, top_share=0.5), {}, fast_ops)
env.auto_reset = False
actor = load_actor(a.policy, env)
n, d = a.num_envs, gs.device
which = torch.arange(n, device=d) % len(a.distances)
angle = torch.where(torch.tensor(a.distances, device=d)[which] < 12, 0.0, 0.35) * (2 * torch.rand(n, device=d) - 1)
env._reset(torch.arange(n, device=d), spot=torch.stack((torch.tensor(a.distances, device=d)[which], angle), -1))
env._refresh()
high = env.high.clone()
obs = env.get_observations()
apex, launch, since = torch.zeros(n, device=d), torch.zeros(n, device=d), torch.zeros(n, device=d)
arrive = torch.full((n, 2), float("nan"), device=d)  # time and speed at the goal line
fell = torch.zeros(n, dtype=torch.bool, device=d)
with torch.inference_mode():
    for _ in range(env.max_episode_length):
        obs = env.step(actor(obs))[0]
        fell |= env.fell
        v = env.ball_vel.norm(dim=-1)
        launch = torch.maximum(launch, v * (since < 0.2))
        flying = env.kicked & (env.ball_pos[:, 0] < 0)
        since += flying * env.dt
        apex = torch.where(flying, torch.maximum(apex, env.ball_pos[:, 2]), apex)
        now = env.kicked & (env.ball_pos[:, 0] >= -0.3) & arrive[:, 0].isnan()  # just before the net slows it
        arrive[now] = torch.stack((since, v), -1)[now]
rows = []
print(f"{'':>16} kicks  goals  no bounce  above 1.6 m  falls  launch  apex  time to line  speed at line")
for i, dist in enumerate(a.distances):
    for name, kind in (("arched", high), ("low-driven", ~high)):
        m = (which == i) & kind
        there = m & ~arrive[:, 0].isnan()
        if not there.any():
            continue
        r = dict(distance=dist, kind=name, kicks=int(m.sum()), goal=env.goal[m].float().mean().item(), air_goal=(env.goal & ~env.bounced)[m].float().mean().item(),
                 high_goal=(env.goal & (env.cross_yz[:, 1] > 1.6))[m].float().mean().item(),
                 fall=fell[m].float().mean().item(), launch=launch[there].median().item(), apex=apex[there].median().item(),
                 time=arrive[there, 0].median().item(), speed=arrive[there, 1].median().item())
        rows.append(r)
        print(f"{dist:4.1f} m {name:>10} {r['kicks']:5d} {100 * r['goal']:6.1f} {100 * r['air_goal']:9.1f} {100 * r['high_goal']:11.1f} {100 * r['fall']:7.2f} {r['launch']:7.1f} {r['apex']:6.2f} {r['time']:9.2f} s {r['speed']:9.1f} m/s")
if a.out:
    json.dump(dict(policy=a.policy, shots=rows), open(a.out, "w"), indent=1)
