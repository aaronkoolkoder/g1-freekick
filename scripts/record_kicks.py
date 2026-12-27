"""Plays the policy from the named showcase positions and stores full state trajectories at 200 Hz.

    python scripts/record_kicks.py logs/run1/best.pt

The goal net is only a recording aid: it brakes a ball that has already crossed the line, so it cannot change a result.
"""
import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import torch

import genesis as gs

POSITIONS = {  # name: (distance m, angle deg)
    "center": (18.0, 0.0),  # free kicks, all from outside the penalty area
    "left_angle": (19.0, 20.0),
    "right_angle": (19.0, -20.0),
    "long_range": (20.0, 0.0),
    "wide": (20.0, 30.0),
    "top_corner": (17.0, 0.0),  # always asked for a top corner, both sides
    "penalty_left": (11.0, 0.0),
    "penalty_right": (11.0, 0.0),
}
CORNERS = {  # just outside the corners of the penalty area, further out than the policy was trained
    "corner_left": (25.0, 48.0),
    "corner_right": (25.0, -48.0),
}
SIDE = {"penalty_left": 1.0, "penalty_right": -1.0}  # aimed to this side, as the kicker sees it: left is +y


class Net:
    """Stops a ball inside the goal at the net, like a slack net does, instead of letting it bounce back out."""

    KEEP = 0.7  # share of the speed towards the net that is left after each 5 ms

    def __init__(self, env):
        from g1fk.scene import BALL_RADIUS, GOAL_DEPTH, GOAL_HEIGHT, GOAL_WIDTH, POST_RADIUS
        self.env, self.dt = env, env.dt / env.k.inner
        self.back = GOAL_DEPTH - BALL_RADIUS
        self.side = GOAL_WIDTH / 2 + POST_RADIUS - BALL_RADIUS
        self.top = GOAL_HEIGHT + POST_RADIUS - BALL_RADIUS
        self.caught = torch.zeros(env.num_envs, dtype=torch.bool, device=gs.device)

    def __call__(self):
        p, v = self.env.ball.get_pos(), self.env.ball.get_dofs_velocity()
        self.caught |= (p[:, 0] > 0.02) & (p[:, 0] < self.back + 0.1) & (p[:, 1].abs() < self.side) & (p[:, 2] < self.top)
        gap = torch.stack((self.back - p[:, 0], self.side - p[:, 1].abs(), self.top - p[:, 2]), -1)
        out = torch.stack((v[:, 0], v[:, 1] * p[:, 1].sign(), v[:, 2]), -1)
        # Braking by KEEP per substep takes v dt / (1 - KEEP) of travel, so start exactly that far from the net.
        brake = self.caught[:, None] & (out > 0) & (gap < out * self.dt / (1 - self.KEEP))
        if brake.any():
            v = v.clone()
            v[:, :3] = torch.where(brake, self.KEEP * v[:, :3], torch.where(brake.any(-1, keepdim=True), 0.93 * v[:, :3], v[:, :3]))
            v[:, 3:] = torch.where(brake.any(-1, keepdim=True), 0.9 * v[:, 3:], v[:, 3:])
            self.env.ball.set_dofs_velocity(v)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("policy")
    p.add_argument("--tries", type=int, default=64)
    p.add_argument("--out", default="renders/kicks.npz")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--close", action="store_true", help="only an easy 2.3 m shot, to look at early policies")
    p.add_argument("--corners", action="store_true", help="free kicks from the corners of the penalty area instead")
    p.add_argument("--loft", type=float, help="height curriculum for the aim points, default: what the policy reached")
    p.add_argument("--runup", metavar="REFERENCE", help="for policies trained with a run-up: the reference made with make_reference.py --runup")
    p.add_argument("--wall", type=int, default=0, metavar="PLAYERS", help="defensive wall on the near-post side")
    p.add_argument("--keeper", metavar="LEVEL", help="scripted goalkeeper: easy, medium, hard or DELAY,SPEED")
    p.add_argument("--top-z", type=float, default=2.0, help="aimed height for the top_corner position")
    a = p.parse_args()
    if a.close:
        POSITIONS = {"close": (2.3, 0.0)}
    if a.corners:
        POSITIONS = CORNERS
    gs.init(backend=gs.gpu, precision="32", logging_level="error", performance_mode=True, seed=a.seed)
    from g1fk.env import FreeKickEnv, fast_ops
    from g1fk.policy import load_actor

    n = a.tries * len(POSITIONS)
    scene = dict(split_substeps=True, randomizable=False, net=True)
    if a.wall or a.keeper:
        from g1fk.blockers import keeper_level
        scene |= dict(wall=a.wall, keeper=keeper_level(a.keeper))
    env = FreeKickEnv(n, dict(level=1.0, style=a.runup, runup=bool(a.runup), full_share=1.0), scene, fast_ops)
    env.auto_reset = False
    actor = load_actor(a.policy, env)
    saved = torch.load(a.policy, map_location="cpu", weights_only=False).get("infos") or {}
    env.loft = a.loft if a.loft is not None else saved.get("loft", 1.0)
    which = torch.arange(len(POSITIONS), device=gs.device).repeat_interleave(a.tries)
    spots = torch.tensor([(d, math.radians(x)) for d, x in POSITIONS.values()], device=gs.device)[which]
    env._reset(torch.arange(n, device=gs.device), spot=spots)
    if "top_corner" in POSITIONS:
        ids = (which == list(POSITIONS).index("top_corner")).nonzero(as_tuple=True)[0]
        side = 1.0 - 2.0 * (torch.arange(len(ids), device=gs.device) % 2)
        y = side * (2.8 + 0.5 * torch.rand(len(ids), device=gs.device))
        env._reset(ids, spot=spots[ids], target=torch.stack((y, torch.full_like(y, a.top_z)), -1))
        env.high[ids] = True
    for name in SIDE.keys() & POSITIONS.keys():
        ids = (which == list(POSITIONS).index(name)).nonzero(as_tuple=True)[0]
        target, high = env.target[ids].clone(), env.high[ids].clone()
        target[:, 0] = SIDE[name] * target[:, 0].abs()
        env._reset(ids, spot=spots[ids], target=target)
        env.high[ids] = high
    env._refresh()
    robot, ball = [env.robot.get_qpos().cpu()], [env.ball.get_qpos().cpu()]
    # Brake before each substep: changing the state after one would clear the motor torques the rewards read.
    net, advance = Net(env), env.k.scene.step
    env.k.scene.step = lambda: (net(), advance())
    count = itertools.count(1)  # keep every second of the 2.5 ms substeps
    every = lambda save: (lambda: next(count) % 2 or save())
    env.k.on_substep = lambda: (robot.append(env.robot.get_qpos().cpu()), ball.append(env.ball.get_qpos().cpu()))
    more, moves = {}, []
    if env.k.blockers:
        poses = lambda: torch.cat([b.poses for b in env.k.blockers], 1).cpu()
        moves, record = [poses()], env.k.on_substep
        env.k.on_substep = lambda: (record(), moves.append(poses()))
    env.k.on_substep = every(env.k.on_substep)
    fell_at = torch.full((n,), 10**6, device=gs.device)
    obs = env.get_observations()
    with torch.inference_mode():
        for i in range(env.max_episode_length):
            obs = env.step(actor(obs))[0]
            fell_at = torch.where(env.fell & (fell_at == 10**6), i, fell_at)
    joints = sorted((j for j in env.robot.joints if j.n_qs == 1), key=lambda j: j.qs_idx_local[0])
    if moves:  # poses of the wall players, then the keeper's body and gloves: (kick, time, body, 7)
        more = dict(blockers=torch.stack(moves, 1).numpy(), wall=a.wall, keeper=np.array(scene["keeper"] or ()))
        more |= {f"{k}_touched": b.touched.cpu().numpy() for k, b in (("wall", env.k.wall), ("keeper", env.k.keeper)) if b}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out, robot=torch.stack(robot, 1).numpy(), ball=torch.stack(ball, 1).numpy(), position=which.cpu().numpy(),
        names=np.array(list(POSITIONS)), joints=np.array([j.name for j in joints]), goal=env.goal.cpu().numpy(),
        fell_at=fell_at.cpu().numpy(),
        kick_step=env.kick_step.cpu().numpy(), speed=env.max_speed.cpu().numpy(), target=env.target.cpu().numpy(),
        cross=env.cross_yz.cpu().numpy(), error=env.cross_err.cpu().numpy(), high=env.high.cpu().numpy(), dt=0.005, **more)
    for i, name in enumerate(POSITIONS):
        m = which == i
        g = m & env.goal
        print(f"{name:12s} goals {env.goal[m].float().mean():.2f} falls {(fell_at[m] < 10**6).float().mean():.2f} "
              f"speed {env.max_speed[m].mean():.1f} m/s  goals crossed at {env.cross_yz[g, 1].mean():.2f} m, "
              f"aimed at {env.target[g, 1].mean():.2f} m")
