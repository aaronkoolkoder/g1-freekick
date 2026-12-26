"""Limits of the scripted goalkeeper, and that it and the wall stop the balls they should and only those."""
import math
import os

import pytest
import torch

os.environ.pop("QD_PERFDISPATCH_FORCE", None)  # read at import; the forced solver exists on the GPU only

from g1fk.blockers import Keeper, chase

DT = 0.005


def test_chase_respects_limits_and_arrives():
    torch.manual_seed(0)
    pos, vel = torch.zeros(500, 2), torch.zeros(500, 2)
    goal = 2 * torch.rand(500, 2) - 1
    for i in range(600):
        if i == 60:
            goal = 2 * torch.rand(500, 2) - 1  # change of mind halfway
        new, v = chase(pos, vel, goal, 2.0, 10.0, DT)
        assert v.norm(dim=-1).max() <= 2.0 + 1e-4
        assert (v - vel).norm(dim=-1).max() <= 10.0 * DT + 1e-4
        assert torch.allclose(new - pos, v * DT, atol=1e-6)
        pos, vel = new, v
    assert (pos - goal).norm(dim=-1).max() < 0.01


@pytest.fixture(scope="module")
def field():
    import genesis as gs

    if not gs._initialized:  # another test file may have done it
        gs.init(backend=gs.cpu, precision="32", logging_level="error", seed=1)  # small enough for the CPU
    from g1fk.scene import KickScene

    k = KickScene(8, split_substeps=True, randomizable=False, wall=2, keeper=(0.2, 2.0))
    k.robot.set_pos(torch.tensor([[-12.0, 0.0, 0.8]], device=gs.device).expand(8, 3))
    return k


def shoot(k, start, aim, speed=9.0, wall=False):
    """Fires balls from (x, y) straight at (y, z) on the goal line, lifted to allow for gravity. Returns the paths."""
    import genesis as gs

    n = k.n_envs
    start = torch.tensor([start] * n, dtype=torch.float32, device=gs.device)
    aim = torch.tensor(aim, dtype=torch.float32, device=gs.device)
    ball = torch.cat((start, torch.full((n, 1), 0.11, device=gs.device)), -1)
    ids = torch.arange(n, device=gs.device)
    for b in k.blockers:
        b.reset(ids, ball, aim)
    if not wall:
        k.wall.poses[..., 0] = 30.0
        k.wall.place()
    q = torch.zeros(n, 7, device=gs.device)
    q[:, :3], q[:, 3] = ball, 1.0
    k.ball.set_qpos(q)
    to = torch.cat((-start[:, :1], aim[:, :1] - start[:, 1:]), -1)
    t = to.norm(dim=-1) / torch.as_tensor(speed, device=gs.device)
    v = torch.zeros(n, 6, device=gs.device)
    v[:, :2], v[:, 2] = to / t[:, None], (aim[:, 1] - 0.11) / t + 0.5 * 9.81 * t
    k.ball.set_dofs_velocity(v)
    path, keeper = [], []
    k.on_substep = lambda: (path.append(k.ball.get_pos().clone()), keeper.append((k.keeper.y.clone(), k.keeper.reach.clone())))
    for _ in range(45):
        k.step()
    k.on_substep = None
    path_ = torch.stack(path)
    print("closest to the line, y, z:", [[round(v, 2) for v in path_[path_[:, i, 0].argmax(), i].tolist()] for i in range(n)])
    return path_, [torch.stack(x) for x in zip(*keeper)]


def scored(path):
    from g1fk.scene import GOAL_HEIGHT, GOAL_WIDTH

    inside = (path[..., 0] > 0.05) & (path[..., 0] < 0.8) & (path[..., 1].abs() < GOAL_WIDTH / 2) & (path[..., 2] < GOAL_HEIGHT)
    return inside.any(0)


def test_keeper_saves_what_it_can_reach(field):
    # Straight at the body, and beside it slowly enough (0.5 s of flight, 0.2 s of it lost to reacting) to get there.
    # Then all four corners at 12 m/s, with 0.13 s left to move: out of reach.
    aim = [(0, 0.6), (0.1, 1.0), (0.35, 0.3), (-0.35, 0.9), (3.3, 2.1), (-3.3, 2.1), (3.3, 0.2), (-3.3, 0.2)]
    path, (y, reach) = shoot(field, (-4.0, 0.0), aim, speed=torch.tensor([8.0] * 4 + [12.0] * 4))
    goal, touched = scored(path), field.keeper.touched
    print("goal", goal.tolist(), "touched", touched.tolist())
    assert touched[:4].all() and not goal[:4].any()
    assert not touched[4:].any() and goal[4:].all()


def test_keeper_motion(field):
    DT = field.keeper.dt  # the substep, finer than the 5 ms above
    aim = [(s * a, z) for s in (-1, 1) for a, z in ((0.5, 0.3), (0.9, 0.3), (0.9, 1.5), (1.2, 0.8))]
    _, (y, reach) = shoot(field, (-5.0, 0.0), aim, speed=8.0)
    delay = round(0.2 / DT)
    assert (y[:delay] - y[0]).abs().max() < 1e-4 and (reach[:delay] - reach[0]).abs().max() < 1e-4  # still reacting
    v = (y[1:] - y[:-1]) / DT
    assert v.abs().max() <= 2.0 + 1e-2 and (v[1:] - v[:-1]).abs().max() / DT <= 2.0 / 0.3 + 0.5
    assert reach.norm(dim=-1).max() <= Keeper.REACH + 1e-4
    assert y[-1, :4].max() < 0 < y[-1, 4:].min()  # it went the right way


def test_keeper_reaches_every_corner_when_the_ball_is_slow(field):
    """It must cover the whole goal, high and low: with a late, slow ball only its limits of reach count."""
    from g1fk.scene import GOAL_HEIGHT, GOAL_WIDTH

    DT = field.keeper.dt
    side, high = GOAL_WIDTH / 2 - 0.3, GOAL_HEIGHT - 0.3
    aim = [(s * side, z) for s in (-1, 1) for z in (0.15, 0.8, 1.5, high)]
    for keeper in [field.keeper]:
        keeper.reset(torch.arange(8), torch.tensor([[-11.0, 0.0, 0.11]]).repeat(8, 1), None)
        keeper.goal_y[:] = torch.tensor([[y] for y, _ in aim]).clamp(0.4 - GOAL_WIDTH / 2, GOAL_WIDTH / 2 - 0.4)
        keeper.goal_reach[:], keeper.reacting[:] = torch.tensor(aim), True
        for i in range(round(2.2 / DT)):
            keeper.advance()
            if i == round(0.75 / DT):
                early = (keeper.poses[:, 1, 1:3] - torch.tensor(aim)).norm(dim=-1)
        late = (keeper.poses[:, 1, 1:3] - torch.tensor(aim)).norm(dim=-1)
    print("gloves to corner after 0.75 s", [round(v, 2) for v in early.tolist()], "after 2.2 s", [round(v, 2) for v in late.tolist()])
    assert late.max() < 0.1 and early.min() > 0.3  # this one runs at 2 m/s


def test_wall_blocks_only_its_side(field):
    from g1fk.scene import GOAL_WIDTH

    # 10 degrees to the left: the near post is at y > 0. Low shots there hit the wall, far-post shots pass it.
    a, d = math.radians(10), 4.5
    aim = [(s * (GOAL_WIDTH / 2 - a), z) for s in (1, -1) for a, z in ((0.3, 0.4), (0.5, 0.4), (0.2, 0.6), (0.4, 0.3))]
    path, _ = shoot(field, (-d * math.cos(a), d * math.sin(a)), aim, speed=10.0, wall=True)
    print("wall touched", field.wall.touched.tolist(), "covers", field.wall.covers.tolist())
    assert field.wall.touched[:4].all() and field.wall.covers[:4].all() and not scored(path)[:4].any()
    assert not field.wall.touched[4:].any() and not field.wall.covers[4:].any()
