"""Plays the policy from the named showcase positions and stores full state trajectories at 200 Hz.

    python scripts/record_kicks.py logs/run1/best.pt
"""
import argparse
import math

import numpy as np
import torch

import genesis as gs

POSITIONS = {  # name: (distance m, angle deg)
    "center": (4.0, 0.0),
    "left_angle": (4.5, 35.0),
    "right_angle": (4.5, -35.0),
    "long_range": (7.0, 0.0),
    "tight_angle": (2.5, 60.0),
}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("policy")
    p.add_argument("--tries", type=int, default=64)
    p.add_argument("--out", default="renders/kicks.npz")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--close", action="store_true", help="only an easy 2.3 m shot, to look at early policies")
    a = p.parse_args()
    if a.close:
        POSITIONS = {"close": (2.3, 0.0)}
    gs.init(backend=gs.gpu, precision="32", logging_level="error", performance_mode=True, seed=a.seed)
    from g1fk.env import FreeKickEnv, fast_ops
    from g1fk.policy import load_actor

    n = a.tries * len(POSITIONS)
    env = FreeKickEnv(n, None, dict(split_substeps=True, randomizable=False), fast_ops)
    env.auto_reset = False
    actor = load_actor(a.policy, env)
    which = torch.arange(len(POSITIONS), device=gs.device).repeat_interleave(a.tries)
    spots = torch.tensor([(d, math.radians(x)) for d, x in POSITIONS.values()], device=gs.device)[which]
    env._reset(torch.arange(n, device=gs.device), spot=spots)
    env._refresh()
    robot, ball = [env.robot.get_qpos().cpu()], [env.ball.get_qpos().cpu()]
    env.k.on_substep = lambda: (robot.append(env.robot.get_qpos().cpu()), ball.append(env.ball.get_qpos().cpu()))
    fell_at = torch.full((n,), 10**6, device=gs.device)
    obs = env.get_observations()
    with torch.inference_mode():
        for i in range(env.max_episode_length):
            obs = env.step(actor(obs))[0]
            fell_at = torch.where(env.fell & (fell_at == 10**6), i, fell_at)
    np.savez_compressed(
        a.out, robot=torch.stack(robot, 1).numpy(), ball=torch.stack(ball, 1).numpy(), position=which.cpu().numpy(),
        names=np.array(list(POSITIONS)), goal=env.goal.cpu().numpy(), fell_at=fell_at.cpu().numpy(),
        kick_step=env.kick_step.cpu().numpy(), speed=env.max_speed.cpu().numpy(), target=env.target.cpu().numpy(),
        cross=env.cross_yz.cpu().numpy(), error=env.cross_err.cpu().numpy(), dt=0.005)
    for i, name in enumerate(POSITIONS):
        m = which == i
        print(f"{name:12s} goals {env.goal[m].float().mean():.2f} falls {(fell_at[m] < 10**6).float().mean():.2f} "
              f"speed {env.max_speed[m].mean():.1f} m/s")
