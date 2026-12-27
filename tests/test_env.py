"""Checks of the rules every result rests on: goals, touches, resets, delay, curriculum and ball physics.

Runs on the CPU with one shared environment; most of the time goes into compiling the simulator.
"""
import math
import os

import pytest
import torch

os.environ.pop("QD_PERFDISPATCH_FORCE", None)  # read at import; the forced solver exists on the GPU only

import genesis as gs

from g1fk.scene import GOAL_HEIGHT, GOAL_WIDTH

N, R = 32, 0.11
# Kept across resets on purpose: statistics, constants, and what the next step or first touch overwrites before use.
KEPT = {"weights", "q_lo", "q_hi", "_y_axis", "_foot_offset", "inner_side", "fell"}


def tensors(env):
    out = {k: v.clone() for k, v in vars(env).items() if isinstance(v, torch.Tensor) and k not in KEPT}
    out |= {"robot state": env.robot.get_qpos().clone(), "robot speed": env.robot.get_dofs_velocity().clone(),
            "ball state": env.ball.get_qpos().clone(), "ball speed": env.ball.get_dofs_velocity().clone(),
            "ball mass": env.ball.get_mass().clone(),
            "friction": env.k.scene.sim.rigid_solver.get_geoms_friction_ratio().clone()}
    return out


def roll_out(env, seed, steps):
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        env.step(torch.randn(N, env.num_actions, generator=g))


@pytest.fixture(scope="module")
def built():
    if not gs._initialized:  # another test file may have done it
        gs.init(backend=gs.cpu, precision="32", logging_level="error", seed=1)
    from g1fk.env import FreeKickEnv

    env = FreeKickEnv(N, dict(level=1.0, loft=1.0, randomize=True))
    env.auto_reset = False
    # What a new environment looks like after one seeded reset, and where it goes from there.
    torch.manual_seed(5)
    env.reset()
    fresh = tensors(env)
    roll_out(env, 9, 10)
    return env, fresh, tensors(env)


@pytest.fixture
def env(built):
    env = built[0]
    env.level = env.loft = 1.0
    env.reset()
    env.strength[:], env.delayed[:] = 1.0, False
    return env


def put_ball(env, pos, vel, ids=slice(None)):
    """Moves the ball between two steps, so that the environment does not mistake the jump for a touch."""
    ids = torch.arange(N)[ids]
    q, v = torch.zeros(len(ids), 7), torch.zeros(len(ids), 6)
    q[:, :3], q[:, 3] = torch.as_tensor(pos, dtype=torch.float32), 1.0
    vel = torch.as_tensor(vel, dtype=torch.float32)
    v[:, : vel.shape[-1]] = vel
    env.ball.set_qpos(q, envs_idx=ids)
    env.ball.set_dofs_velocity(v, envs_idx=ids)
    env.prev_ball_pos[ids], env.prev_ball_vel[ids] = q[:, :3], v[:, :3]


def robot_away(env):
    q = env.robot.get_qpos().clone()
    q[:, 0] = -12.0
    env.robot.set_qpos(q)


def shoot(env, y, z, speed=9.0, start=2.0):
    """Fires balls from straight in front of (y, z) on the goal line, lifted to allow for gravity."""
    y, z = torch.as_tensor(y), torch.as_tensor(z)
    t = start / speed
    vel = torch.stack((torch.full((N,), speed), torch.zeros(N), torch.full((N,), 0.5 * 9.81 * t)), -1)
    put_ball(env, torch.stack((torch.full((N,), -start), y, z), -1), vel)


def coast(env, steps):
    """Steps without actions and returns the ball's path."""
    path = [env.ball.get_pos().clone()]
    for _ in range(steps):
        env.step(torch.zeros(N, env.num_actions))
        path.append(env.ball.get_pos().clone())
    return torch.stack(path)


def towards_right_foot(env):
    """Position and velocity of a ball on the ground that is about to hit the right foot."""
    foot = env.foot_pos[:, 1]
    away = torch.nn.functional.normalize((env.ball_pos - foot) * torch.tensor([1.0, 1.0, 0.0]), dim=-1)
    return torch.cat(((foot + 0.36 * away)[:, :2], torch.full((N, 1), R)), -1), -4.0 * away


def crossing(path):
    """Where each path first passes x = 0, worked out here and not taken from the environment."""
    at, seen = torch.zeros(N, 2), torch.zeros(N, dtype=torch.bool)
    for a, b in zip(path[:-1], path[1:]):
        c = (a[:, 0] < 0) & (b[:, 0] >= 0) & ~seen
        f = (-a[:, 0] / (b[:, 0] - a[:, 0]).clamp_min(1e-6))[:, None]
        at, seen = torch.where(c[:, None], (a + f * (b - a))[:, 1:], at), seen | c
    return at, seen


# ---- goals -----------------------------------------------------------------------------------------------------
def test_goal_only_between_posts_and_under_bar(env):
    robot_away(env)
    side = torch.tensor([1.0, -1.0]).repeat(N // 2)
    y = side * torch.linspace(0.0, GOAL_WIDTH / 2 - 0.15, N)  # the ball's edge stays 4 cm clear of the post
    z = torch.linspace(0.3, 1.6, N).flip(0)
    kind = torch.arange(N) % 4
    y = torch.where(kind == 1, side * (GOAL_WIDTH / 2 + 0.29), y)  # 6 cm past the outside of the post
    z = torch.where(kind == 2, GOAL_HEIGHT + 0.34, z)  # 11 cm over the bar
    shoot(env, y, z)
    at, seen = crossing(coast(env, 25))
    want = (kind == 0) | (kind == 3)
    assert seen.all()
    assert (at - torch.stack((y, z), -1)).norm(dim=-1).max() < 0.08  # the shots went where the test meant them to go
    assert env.goal.tolist() == want.tolist()
    assert env.resolved.all()
    assert torch.allclose(env.cross_yz, at, atol=1e-4)
    assert torch.allclose(env.cross_err, (at - env.target).norm(dim=-1), atol=1e-4)


def test_body_touch_voids_the_goal(env):
    base, face = env.base_pos.clone(), env.base_quat.clone()
    yaw = 2 * torch.atan2(face[:, 3], face[:, 0])
    ahead = torch.stack((yaw.cos(), yaw.sin()), -1)
    hit = torch.arange(N) % 2 == 0
    pos = torch.cat((base[:, :2] + 0.55 * ahead, torch.full((N, 1), 0.85)), -1)
    vel = torch.cat((-5.0 * ahead, torch.full((N, 1), 0.5)), -1)
    put_ball(env, pos[hit], vel[hit], hit)  # against the hips and belly
    coast(env, 6)
    assert env.touched_body[hit].all() and not env.touched_body[~hit].any()
    robot_away(env)
    shoot(env, torch.zeros(N), torch.full((N,), 0.8))
    _, seen = crossing(coast(env, 20))
    assert seen.all()
    assert env.goal.tolist() == (~hit).tolist()


def test_a_hard_shot_off_the_boot_is_no_body_touch(env):
    """At 19 m/s the ball is 0.4 m away at the end of the step in which it leaves the boot."""
    foot = env.foot_pos[:, 1]
    pos, vel = towards_right_foot(env)
    away = -vel / 4.0
    put_ball(env, torch.cat(((foot + 0.22 * away)[:, :2], pos[:, 2:]), -1), 0.0 * vel)
    coast(env, 1)
    env.kicked[:] = env.touched_body[:] = False
    env.ball.set_dofs_velocity(torch.cat((19.0 * away, torch.zeros(N, 3)), -1))  # as if the boot had just hit it
    coast(env, 1)
    gap = (env.ball_pos - env.foot_pos[:, 1]).norm(dim=-1)
    assert (gap > 0.45).all()
    assert env.kicked.all() and not env.touched_body.any()


def test_post_hits_are_judged_by_where_the_ball_crosses(env):
    robot_away(env)
    y = (GOAL_WIDTH / 2 + torch.linspace(-0.18, 0.28, N)) * torch.tensor([1.0, -1.0]).repeat(N // 2)  # from just inside to just outside
    shoot(env, y, torch.full((N,), 0.7))
    path = coast(env, 60)
    at, seen = crossing(path)
    inside = seen & (at[:, 0].abs() < GOAL_WIDTH / 2) & (at[:, 1] < GOAL_HEIGHT)
    hit = (path[-1, :, 1] - y).abs() > 0.05
    print("touched the post", int(hit.sum()), "goals", int(env.goal.sum()), "bounced back", int((hit & ~seen).sum()))
    assert hit.sum() >= 5 and (hit & ~env.goal).any()
    assert env.goal.tolist() == inside.tolist()
    # A ball that counted must really be in, not have dipped over the line and come back out.
    assert (path[-1][env.goal, 0] > R).all()


# ---- one shot per attempt ----------------------------------------------------------------------------------------
def test_shot_is_judged_once(env):
    from g1fk.env import SHOT_DELAY

    env.delayed[:] = False
    judged, events = [], env._events
    env._events = lambda: judged.append(events()) or judged[-1]
    try:
        for _ in range(3):  # three separate touches, each long after the one before
            put_ball(env, *towards_right_foot(env))
            coast(env, SHOT_DELAY + 5)
    finally:
        env._events = events
    touched = env.kicked
    assert touched.float().mean() > 0.9
    shots = torch.stack([e["shot"] for e in judged])
    assert (shots.sum(0)[touched] == 1).all() and not shots[:, ~touched].any()
    when = shots.int().argmax(0) + 1  # step counts start at 1
    assert (when == env.kick_step + SHOT_DELAY)[touched].all()


# ---- resets ------------------------------------------------------------------------------------------------------
def differences(a, b, tol=0.0):
    return {k: (a[k].float() - b[k].float()).abs().max().item() for k in a
            if a[k].shape != b[k].shape or (a[k].float() - b[k].float()).abs().max() > tol}


def test_reset_clears_everything(built):
    env, fresh, later = built
    env.level = env.loft = 1.0
    roll_out(env, 3, 40)
    shoot(env, torch.zeros(N), torch.full((N,), 0.8))
    coast(env, 20)
    assert env.goal.any() and differences(fresh, tensors(env))
    torch.manual_seed(5)
    env.reset()
    left = differences(fresh, tensors(env))
    assert left.pop("ball mass", 0.0) < 1e-6  # kg: Genesis scales the old mass to the new one, which rounds
    assert left == {}
    roll_out(env, 9, 10)  # and nothing hidden in the simulator changes what happens next
    assert differences(later, tensors(env), 1e-3) == {}


def test_partial_reset_leaves_the_others_alone(env):
    roll_out(env, 4, 15)
    before, ids = tensors(env), torch.arange(0, N, 2)
    env._reset(ids)
    env._refresh()
    after, rest = tensors(env), torch.arange(1, N, 2)
    same = lambda x: {k: v[rest] for k, v in x.items() if v.shape[:1] == (N,)}
    assert differences(same(before), same(after), 1e-6) == {}
    assert (env.episode_length_buf[ids] == 0).all() and (env.episode_length_buf[rest] == 15).all()


# ---- control delay -----------------------------------------------------------------------------------------------
def test_delay_is_exactly_one_step(env):
    half = N // 2
    q = env.robot.get_qpos().clone()
    q[half:] = q[:half]
    env.robot.set_qpos(q)
    put_ball(env, [[-3.0, 9.0, R]] * N, torch.zeros(N, 3))  # out of the way
    env.k.ground.set_friction_ratio(torch.ones(N, 1), envs_idx=torch.arange(N))
    env._refresh()
    env.delayed[:half], env.delayed[half:] = True, False
    a = torch.randn(9, half, env.num_actions, generator=torch.Generator().manual_seed(2))
    for i in range(8):
        shifted = a[i - 1] if i else torch.zeros_like(a[0])
        env.step(torch.cat((a[i], shifted)))  # the second half is told by hand to be one step late
        assert torch.allclose(env.q[:half], env.q[half:], atol=1e-4), f"step {i}"
        env.last_actions[half:] = 0.0
    env.delayed[:half] = False
    env.step(torch.cat((a[8], a[7])))  # without the delay the same commands must not match
    assert (env.q[:half] - env.q[half:]).abs().max() > 1e-3


# ---- friction ------------------------------------------------------------------------------------------------------
def contact_frictions(env):
    """Friction coefficients the solver used in the contacts of the last substep: {(entity, entity): [(robot, mu)]}."""
    k, solver = env.k, env.k.scene.sim.rigid_solver
    feet = [g.idx for g in k.robot.geoms if "ankle_roll" in g.link.name]
    name = {i: "foot" for i in feet} | {k.ball.geoms[0].idx: "ball", k.ground.geoms[0].idx: "ground",
                                        k.ball_ground.geoms[0].idx: "grass"}
    state = solver.collider.collider_state
    count, data = state.n_contacts.to_numpy(), state.contact_data
    a, b, mu = data.geom_a_idx.to_numpy(), data.geom_b_idx.to_numpy(), data.friction.to_numpy()
    out = {}
    for i in range(N):
        for c in range(count[i]):
            pair = tuple(sorted((name.get(int(a[c, i]), "other"), name.get(int(b[c, i]), "other"))))
            out.setdefault(pair, []).append((i, float(mu[c, i])))
    return out


def test_boot_and_ground_friction(env):
    """Genesis uses the larger value of a pair, so a robot that is too grippy silently wins over the ball's 0.6."""
    assert env.cfg["randomize"]
    seen = {}
    put_ball(env, *towards_right_foot(env))
    def look():  # a contact with the ball is shorter than a control step
        for pair, found in contact_frictions(env).items():
            seen.setdefault(pair, []).extend(found)

    env.k.on_substep = look
    for _ in range(8):
        env.step(torch.zeros(N, env.num_actions))
    env.k.on_substep = None
    print({p: (len(f), round(min(m for _, m in f), 3), round(max(m for _, m in f), 3)) for p, f in seen.items()})
    robots = lambda pair: {i for i, _ in seen[pair]}
    assert len(robots(("ball", "foot"))) > 0.9 * N and len(robots(("foot", "ground"))) == N
    for pair in (("ball", "foot"), ("ball", "grass")):
        assert all(mu == pytest.approx(0.6, abs=1e-3) for _, mu in seen[pair]), pair
    ground = torch.tensor([dict(seen[("foot", "ground")])[i] for i in range(N)])
    assert ground.min() >= 0.7 - 1e-3 and ground.max() <= 1.3 + 1e-3
    assert ground.min() < 0.85 and ground.max() > 1.15  # 32 draws have to spread over the documented range
    assert torch.allclose(ground, 1.0 + env.dr[:, 1], atol=1e-3)  # and the critic is told the truth about it


def test_feet_and_ball_have_their_own_ground(env):
    seen = set()
    put_ball(env, *towards_right_foot(env))
    env.k.on_substep = lambda: seen.update(contact_frictions(env))
    for _ in range(8):
        env.step(torch.zeros(N, env.num_actions))
    env.k.on_substep = None
    assert ("foot", "ground") in seen and ("ball", "grass") in seen
    assert ("foot", "grass") not in seen and ("ball", "ground") not in seen


# ---- curriculum ----------------------------------------------------------------------------------------------------
def test_level_follows_success(env):
    everyone, c = torch.arange(N), env.cfg
    env.fell = torch.zeros(N, dtype=torch.bool)
    env.high[:] = False
    try:
        env.level, env.success_rate = 0.5, 0.5  # between the thresholds nothing moves
        env.goal[:] = torch.arange(N) % 2 == 0
        env._log(everyone)
        assert env.level == 0.5
        env.success_rate, env.goal[:] = c["promote_at"] + 0.05, True
        env._log(everyone)
        assert env.level == pytest.approx(0.5 + c["level_step"] * N / 2000)
        env.level, env.success_rate, env.goal[:] = 0.5, c["demote_at"] - 0.05, False
        env._log(everyone)
        assert env.level == pytest.approx(0.5 - c["level_step"] * N / 2000)
        for start, goal in ((0.9999, True), (0.0001, False)):
            env.level, env.success_rate, env.goal[:] = start, float(goal), goal
            for _ in range(5):
                env._log(everyone)
            assert env.level == float(goal)
        env.level = 0.0
        near, far, angle = env.spot_range()
        assert (near, far, round(math.degrees(angle))) == (env.cfg["dist_min"], env.cfg["dist_min"] + 0.5, 8)
        env.level = 1.0
        near, far, angle = env.spot_range()
        assert (near, far, round(math.degrees(angle))) == (env.cfg["dist_min"], env.cfg["dist_max"], 45)
    finally:
        env.success_rate = env.top_rate = 0.0


def test_loft_follows_top_corner_hits(env):
    everyone, c = torch.arange(N), env.cfg
    env.fell = torch.zeros(N, dtype=torch.bool)
    env.goal[:], env.high[:] = True, True
    try:
        env.target[:, 1] = 1.4
        env.cross_yz[:, 1] = 1.4 - 0.25  # a goal within 0.3 m of the aimed height
        env.loft, env.top_rate = 0.5, c["top_promote_at"] + 0.05
        env._log(everyone)
        assert env.loft > 0.5
        rate = env.top_rate
        env.cross_yz[:, 1] = 1.4 - 0.35  # a goal, but too low to count as a top corner
        env._log(everyone)
        assert env.top_rate < rate
        env.loft, env.top_rate = 0.5, c["top_demote_at"] - 0.05
        env._log(everyone)
        assert env.loft < 0.5
        env.high[:], env.loft, env.top_rate = False, 0.5, 1.0  # low shots say nothing about height
        env._log(everyone)
        assert (env.loft, env.top_rate) == (0.5, 1.0)
    finally:
        env.success_rate = env.top_rate = 0.0


# ---- ball ----------------------------------------------------------------------------------------------------------
def test_flight_prediction_matches_the_simulator(env):
    from g1fk import core

    robot_away(env)
    env.ball.set_mass(torch.full((N,), 0.43), envs_idx=torch.arange(N))
    g = torch.Generator().manual_seed(11)
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(N, generator=g)
    speed, up = u(7.0, 11.0), u(0.05, 0.45)  # shots like the policy's
    x = -(2.0 + u(0.0, 1.0) * 2.4 * (speed - 5.0))  # up to 6.8 m for the slowest, 16.4 m for the fastest
    vel = torch.stack((speed * up.cos(), u(-1.0, 1.0), speed * up.sin(), u(-10, 10), u(-20, 5), u(0, 20)), -1)
    pos = torch.stack((x, u(-1, 1) + 8.0, torch.full((N,), 0.2)), -1)  # beside the goal, so that no post is in the way
    put_ball(env, pos, vel)
    y, z, _, hit = core.predict_crossing(pos, vel[:, :3], vel[:, 3:])
    path = coast(env, 230)
    at, seen = crossing(path)
    assert hit.all() and seen.all()
    dy, dz = (y - at[:, 0]).abs(), (z - at[:, 1]).abs()
    bounced = torch.stack([(p[:, 2] < R + 0.02) & (p[:, 0] < 0) for p in path[1:]]).any(0)
    print(f"in the air: {int((~bounced).sum())} dy {dy[~bounced].max():.3f} dz {dz[~bounced].max():.3f}")
    print(f"bounced: {int(bounced.sum())} dy {dy[bounced].max():.3f} dz {dz[bounced].max():.3f} mean {dy[bounced].mean():.3f} {dz[bounced].mean():.3f}")
    # The aim reward fades over 0.25 m (core.AIM_TIGHT). A clean flight must be right to a fifth of that. After a
    # bounce the mean error may reach half of it, because the simulator's restitution varies with the impact speed.
    assert max(dy[~bounced].max(), dz[~bounced].max()) < core.AIM_TIGHT / 5
    # Long shots roll for up to 3 s, and small differences in the curl add up.
    near = bounced & (x > -9.0)
    print(f"bounced, up to 9 m: dy {dy[near].mean():.3f}, further: dy {dy[bounced & ~near].mean():.3f}")
    assert max(dy[near].mean(), dz[bounced].mean()) < core.AIM_TIGHT / 2
    assert dy[bounced].mean() < core.AIM_TIGHT


def test_goals_through_the_air_are_told_from_bounced_ones(env):
    from g1fk import core

    robot_away(env)
    env.ball.set_mass(torch.full((N,), 0.43), envs_idx=torch.arange(N))
    g = torch.Generator().manual_seed(3)
    speed, up = 9.0 + 4.0 * torch.rand(N, generator=g), 0.1 + 0.5 * torch.rand(N, generator=g)
    vel = torch.stack((speed * up.cos(), torch.zeros(N), speed * up.sin(), torch.zeros(N), -20 * torch.rand(N, generator=g), torch.zeros(N)), -1)
    pos = torch.tensor([[-7.5, 8.0, 0.11]]).repeat(N, 1)  # beside the goal, so that no post is in the way
    put_ball(env, pos, vel)
    env.kicked[:], env.kick_step[:] = True, env.episode_length_buf - 10
    lands = core.carry(pos, vel[:, :3], vel[:, 3:])
    path = coast(env, 150)
    # The path itself: the last point before the first upward turn, or the ground.
    vz = path[1:, :, 2] - path[:-1, :, 2]
    first = torch.tensor([next(a for a in range(1, 150) if vz[a, i] > vz[a - 1, i] + 0.004) for i in range(N)])
    x = path[first, torch.arange(N), 0]
    short = lands < -0.4
    print("land at", [round(v, 1) for v in lands.tolist()], "off by at most", round(float((lands - x)[short].abs().max()), 2))
    assert (lands - x)[short].abs().max() < 0.35  # a control step is 0.2 m of flight
    sure = lands.abs() > 0.4
    assert env.bounced[sure].tolist() == short[sure].tolist() and short.sum() > 5 and (~short).sum() > 5


def test_bounce_and_roll_like_a_football_on_turf(env):
    """FIFA turf tests: a 2 m drop rebounds 0.60-0.85 m, a ball leaving a 1 m ramp rolls 4-8 m."""
    robot_away(env)
    env.ball.set_mass(torch.full((N,), 0.43), envs_idx=torch.arange(N))
    drop = torch.arange(N) % 2 == 0
    v0 = math.sqrt(2 * 9.81 / (5 / 3))  # a hollow ball after rolling down 1 m
    pos = torch.tensor([[-10.0, 8.0, R]]).repeat(N, 1)
    vel = torch.zeros(N, 6)
    pos[drop, 2] += torch.linspace(1.9, 2.1, int(drop.sum()))
    vel[~drop, 0], vel[~drop, 4] = v0, v0 / R
    put_ball(env, pos, vel)
    path = coast(env, 400)
    z = path[:, drop, 2] - R
    low = (z[1:] > z[:-1]).float().argmax(0)
    rebound = torch.stack([z[i:, j].max() for j, i in enumerate(low.tolist())])
    rolled = path[-1, ~drop, 0] + 10.0
    print(f"rebound {rebound.mean():.2f} m, roll {rolled.mean():.2f} m, end speed {env.ball_vel[~drop].norm(dim=-1).max():.3f}")
    assert 0.60 < rebound.mean() < 0.85  # single bounces scatter with the moment of impact at this step size
    assert ((rebound > 0.5) & (rebound < 1.1)).all()
    assert ((rolled > 4.0) & (rolled < 8.0)).all()
    assert env.ball_vel[~drop].norm(dim=-1).max() < 0.05  # it has stopped


def test_a_kick_is_a_short_strike(env):
    """High-speed footage shows 8-10 ms of contact. A soft contact lets the foot carry the ball and add far too much speed."""
    put_ball(env, *towards_right_foot(env))
    touching = []
    env.k.on_substep = lambda: touching.append({i for i, _ in contact_frictions(env).get(("ball", "foot"), [])})
    for _ in range(12):
        env.step(torch.zeros(N, env.num_actions))
    env.k.on_substep = None
    step_ms = 1000 * env.dt / env.k.inner
    runs = []
    for i in range(N):
        n = 0
        for t in touching + [set()]:
            if i in t:
                n += 1
            elif n:
                runs.append(n * step_ms)
                break
    print("first contacts, ms:", sorted(runs))
    assert len(runs) > N / 2 and sum(runs) / len(runs) < 16


def test_motors_weaken_with_speed(env):
    k = env.k
    env.reset()
    k.goal_q = env.q + 100.0  # as hard as they can
    sent = {}
    real = k.robot.control_dofs_position
    k.robot.control_dofs_position = lambda target, idx: sent.update(target=target)
    try:
        for share, want in ((0.0, 1.0), (0.4, 1.0), (0.75, 0.5), (1.0, 0.0), (1.25, -0.5)):
            v = torch.zeros(N, k.robot.n_dofs)
            v[:, k.motor_idx] = share * k.speed_limit
            k.robot.set_dofs_velocity(v)
            k._motors()
            dq, q = k.robot.get_dofs_velocity(k.motor_idx), k.robot.get_dofs_position(k.motor_idx)
            torque = k.kp * (sent["target"] - q) - k.kd * dq
            assert torch.allclose(torque / k.torque_limit, torch.full_like(torque, want), atol=2e-2), share
    finally:
        k.robot.control_dofs_position = real
        k.goal_q = None
        env.reset()
