"""Runs a policy on a grid of shooting positions and writes per-position metrics.

    python scripts/evaluate.py logs/run1/best.pt --out docs/data/eval.json

Every attempt runs for the full episode without resets, so falls after the goal are counted.
"""
import argparse
import json
import math

import torch

import genesis as gs

p = argparse.ArgumentParser()
p.add_argument("policy")
p.add_argument("--out", default="docs/data/eval.json")
p.add_argument("--per-cell", type=int, default=200)
p.add_argument("--num-envs", type=int, default=4096)
p.add_argument("--distances", type=float, nargs="*", default=[5, 6, 8, 11, 14, 16.5, 18, 20])
p.add_argument("--angles", type=float, nargs="*", default=[-45, -30, -15, 0, 15, 30, 45])
p.add_argument("--set-pieces", action="store_true", help="free kicks from just outside the penalty area and penalties instead of the grid")
p.add_argument("--randomize", action="store_true", help="random physics, control delay and sensor noise, as in training")
p.add_argument("--runup", metavar="REFERENCE", help="for policies trained with a run-up: the reference made with make_reference.py --runup")
p.add_argument("--wall", type=int, default=0, metavar="PLAYERS", help="defensive wall on the near-post side")
p.add_argument("--keeper", metavar="LEVEL", help="scripted goalkeeper: easy, medium, hard or DELAY,SPEED")
p.add_argument("--seed", type=int, default=123)
a = p.parse_args()

gs.init(backend=gs.gpu, precision="32", logging_level="error", performance_mode=True, seed=a.seed)
from g1fk.env import FreeKickEnv, fast_ops
from g1fk.policy import load_actor

scene = dict(randomizable=a.randomize)
if a.wall or a.keeper:
    from g1fk.blockers import keeper_level
    # Opponents move and are checked every physics substep (5 ms).
    scene |= dict(wall=a.wall, keeper=keeper_level(a.keeper), split_substeps=True)
env = FreeKickEnv(a.num_envs, dict(style=a.runup, runup=bool(a.runup), full_share=1.0, randomize=a.randomize, level=1.0, loft=1.0, obs_noise=0.02 if a.randomize else 0.0), scene, fast_ops)
env.auto_reset = False
actor = load_actor(a.policy, env)
cells = [(d, ang) for d in a.distances for ang in a.angles]
if a.set_pieces:  # as many penalties as kicks from five of the free-kick spots
    cells = [(d, ang) for d in (17, 18, 19, 20) for ang in (-10, 0, 10)] + [(d, ang) for d in (19, 20) for ang in (-28, -20, 20, 28)] + [(11, 0)] * 5
todo = torch.arange(len(cells), device=gs.device).repeat(a.per_cell)
table = torch.tensor([(d, math.radians(x)) for d, x in cells], device=gs.device)
rows, extra = [], []
everyone = torch.arange(a.num_envs, device=gs.device)
with torch.inference_mode():
    for start in range(0, len(todo), a.num_envs):
        cell = todo[start:start + a.num_envs]
        m = len(cell)
        cell = torch.cat((cell, cell.new_zeros(a.num_envs - m)))
        env._reset(everyone, spot=table[cell])
        env._refresh()
        obs = env.get_observations()
        fell = torch.zeros(a.num_envs, dtype=torch.bool, device=gs.device)
        goal_up = fell.clone()
        for _ in range(env.max_episode_length):
            before = env.goal.clone()
            obs = env.step(actor(obs))[0]
            goal_up |= env.goal & ~before & ~fell
            fell |= env.fell
        rows.append(torch.stack((cell.float(), env.goal.float(), fell.float(), env.max_speed, env.cross_err,
                                 env.kicked.float(), env.touched_body.float(), (env.goal & ~fell).float(),
                                 (env.goal & ~env.bounced).float()), -1)[:m])
        if env.k.blockers:
            w, g = env.k.wall, env.k.keeper
            none = torch.zeros_like(env.goal)
            extra.append(torch.stack((w.touched if w else none, w.present if w else none, w.covers if w else none,
                                      g.touched if g else none, env.high), -1)[:m])
r = torch.cat(rows)
out = []
for i, (d, ang) in enumerate(cells):
    c = r[r[:, 0] == i]
    g = c[:, 1] > 0
    out.append(dict(distance=d, angle=ang, attempts=len(c), goal=c[:, 1].mean().item(), fall=c[:, 2].mean().item(),
                    ball_speed=c[:, 3].mean().item(), touch=c[:, 5].mean().item(), body_touch=c[:, 6].mean().item(),
                    clean_goal=c[:, 7].mean().item(), air_goal=c[:, 8].mean().item(), target_error=c[g, 4].mean().item() if g.any() else None))
result = dict(policy=a.policy, randomize=a.randomize, attempts=len(r), goal=r[:, 1].mean().item(),
              fall=r[:, 2].mean().item(), clean_goal=r[:, 7].mean().item(),
              air_goal=r[:, 8].mean().item(), cells=out)
if extra:
    x, goal = torch.cat(extra), r[:, 1] > 0
    share = lambda m, of: dict(attempts=int(of.sum()), rate=(m & of).sum().item() / max(1, int(of.sum())))
    every = torch.ones_like(goal)
    result["opponents"] = dict(
        wall=a.wall, keeper=scene["keeper"], hit_wall=share(x[:, 0], x[:, 1]), goal_wall_in_line=share(goal, x[:, 2]),
        goal_wall_not_in_line=share(goal, x[:, 1] & ~x[:, 2]), keeper_touched=share(x[:, 3], every),
        saved=share(x[:, 3] & ~goal, every), goal_high=share(goal, x[:, 4]), goal_low=share(goal, ~x[:, 4]))
if a.set_pieces:
    mean = lambda cs: dict(attempts=sum(c["attempts"] for c in cs), **{k: sum(c[k] for c in cs) / len(cs) for k in ("goal", "air_goal", "fall", "ball_speed")})
    result = dict(policy=a.policy, free_kicks=dict(**mean(out[:20]), cells=out[:20]), penalties=mean(out[20:]))
    json.dump(result, open(a.out, "w"), indent=1)
    for name in ("free_kicks", "penalties"):
        print(name, " ".join(f"{k} {v:.4g}" for k, v in result[name].items() if k != "cells"))
    raise SystemExit
json.dump(result, open(a.out, "w"), indent=1)
print(f"{len(r)} attempts, goal {100 * result['goal']:.1f}%, fall {100 * result['fall']:.1f}%")
for key, v in result.get("opponents", {}).items():
    print(f"  {key}: " + (f"{100 * v['rate']:.1f}% of {v['attempts']}" if isinstance(v, dict) else str(v)))
for key in ("goal", "air_goal", "fall", "ball_speed", "target_error"):
    print(key)
    print("  dist " + " ".join(f"{x:6.0f}" for x in a.angles))
    for d in a.distances:
        vals = [c[key] for c in out if c["distance"] == d]
        k = 100 if key in ("goal", "air_goal", "fall") else 1
        print(f"  {d:4.1f} " + " ".join("     -" if v is None else f"{k * v:6.{0 if k == 100 else 2}f}" for v in vals))
