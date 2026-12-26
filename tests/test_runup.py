"""Run-up mode, on the CPU. Needs assets/motion/runup.npz (scripts/make_reference.py CLIP --runup 0.35)."""
import os
from pathlib import Path

os.environ.pop("QD_PERFDISPATCH_FORCE", None)  # read at import; the forced solver exists on the GPU only

import pytest
import torch

REF = Path(__file__).resolve().parent.parent / "assets/motion/runup.npz"
pytestmark = pytest.mark.skipif(not REF.exists(), reason="reference motion not built")
N = 24


@pytest.fixture(scope="module")
def env():
    import genesis as gs

    if not gs._initialized:
        gs.init(backend=gs.cpu, precision="32", logging_level="error", seed=1)
    from g1fk import core
    from g1fk.env import FreeKickEnv

    e = FreeKickEnv(N, dict(level=1.0, loft=1.0, style=str(REF), runup=True, stand_noise=0.0, joint_noise=0.0), {}, core)
    e.auto_reset = False
    return e


def start(env, share):
    env.cfg["full_share"] = share
    env._reset(torch.arange(N, device=env.device))
    env._refresh()


def test_starts_on_the_path_with_the_velocity_of_the_reference(env):
    start(env, 0.0)
    pos, quat, q, vel, ang = env.base_pos.clone(), env.base_quat.clone(), env.q.clone(), env.base_vel.clone(), env.base_ang.clone()
    assert len(env.episode_length_buf.unique()) > 5
    assert env.episode_length_buf.max() < env.lead + 0.21 / env.dt  # at least latest_start before contact
    from g1fk import style
    ahead = style.start_state(env.style, env.style.t0 + env.episode_length_buf * env.dt + 0.02, env.ball_spot, env.shot_yaw)
    assert ((ahead["pos"] - pos)[:, :2] / 0.02 - vel[:, :2]).norm(dim=-1).max() < 0.25
    assert ((ahead["q"] - q) / 0.02 - env.dq).abs().max() < 2.5
    # Angular velocity convention: integrating it for one step has to lead to the next orientation.
    w, v = quat[:, :1], quat[:, 1:]
    d = 0.5 * 0.02 * torch.cat((-(ang * v).sum(-1, keepdim=True), w * ang + torch.cross(ang, v, dim=-1)), -1)
    nxt = quat + d
    nxt = nxt / nxt.norm(dim=-1, keepdim=True)
    assert (1 - (nxt * ahead["quat"]).sum(-1).abs()).max() < 2e-4
    gap = (env.ball_pos - env.base_pos)[:, :2].norm(dim=-1)
    assert 0.4 < gap.min() and gap.max() < 1.35


def test_full_start_stands_behind_and_left_of_the_ball(env):
    start(env, 1.0)
    assert env.full.all() and (env.episode_length_buf == 0).all()
    line = torch.stack((env.shot_yaw.cos(), env.shot_yaw.sin()), -1)
    off = (env.base_pos - env.ball_pos)[:, :2]
    along, left = (off * line).sum(-1), off[:, 1] * line[:, 0] - off[:, 0] * line[:, 1]
    assert torch.allclose(along, torch.full_like(along, -1.12), atol=0.03) and torch.allclose(left, torch.full_like(left, 0.51), atol=0.03)
    assert env.base_vel.norm(dim=-1).max() < 0.1


def test_on_reference_earns_full_style_and_standing_still_does_not(env):
    start(env, 0.0)
    from g1fk import core, style
    g = torch.zeros(N, 3); g[:, 2] = -1
    s = dict(q=env.q, base_pos=env.base_pos, base_quat=env.base_quat, gravity=core.rotate_inverse(env.base_quat, g),
             foot_pos=env.foot_pos, shot_yaw=env.shot_yaw, time=(env.episode_length_buf - env.lead) * env.dt,
             kick_time=torch.full((N,), 1e4), kicked=env.kicked)
    terms = style.tracking_rewards(s, env.style, env.style_weights, 1.0)[1]
    assert (terms / env.style_weights).min() > 0.97
    assert style.path_reward(s, env.style, env.ball_spot, 1.0)[0].min() > 0.97 * style.PATH_WEIGHT
    late = dict(s, time=torch.full((N,), style.CONTACT_AT))  # still far away when the kick is due
    start(env, 1.0)
    late["base_pos"] = env.base_pos
    assert style.path_reward(late, env.style, env.ball_spot, 1.0)[0].max() < 0.01


def test_backswing_needs_a_planted_foot_and_early_kicks_earn_nothing(env):
    start(env, 1.0)
    for _ in range(3):
        env.step(torch.zeros(N, env.num_actions))
    assert (env.back <= 0.41).all()  # standing 1.2 m behind the ball is no back-swing
    env.kicked[:], env.kick_step[:] = True, env.lead + 5  # 0.46 s before the reference meets the ball
    assert env._events()["ready"].max() == 0
    env.kick_step[:] = env.lead + 28
    assert env._events()["ready"].min() > 0.85


def test_episode_clock(env):
    start(env, 1.0)
    obs = env.get_observations()["policy"]
    assert env.lead == 82 and env.max_episode_length == 342  # 4 s of kick and 1.2 s for long shots
    assert torch.allclose(obs[:, 88], torch.full((N,), 1 + 82 / 200))  # time left on the clock of the standing kick


def test_the_reference_does_not_wait_for_the_ball(env):
    from g1fk import core, style
    start(env, 0.0)
    g = torch.zeros(N, 3); g[:, 2] = -1
    at_contact = style.start_state(env.style, torch.zeros(N), env.ball_spot, env.shot_yaw)
    pose = dict(q=at_contact["q"], base_pos=at_contact["pos"], base_quat=at_contact["quat"],
                gravity=core.rotate_inverse(at_contact["quat"], g), shot_yaw=env.shot_yaw,
                kick_time=torch.full((N,), 1e4), kicked=torch.zeros(N, dtype=torch.bool))
    ref = env.style.at(torch.zeros(N))["feet"]
    q = at_contact["quat"][:, None].expand(-1, 2, -1) * torch.tensor([1.0, -1.0, -1.0, -1.0])
    pose["foot_pos"] = at_contact["pos"][:, None] + style.rotate_inverse(q, ref)
    total = lambda t: style.tracking_rewards(dict(pose, time=torch.full((N,), t)), env.style, env.style_weights, 1.0)[0].mean()
    assert total(style.CONTACT_AT + 0.3) < 0.4 * total(style.CONTACT_AT)  # frozen in the pose of contact


def test_skipping_the_swing_costs_the_swing_reward(env):
    from g1fk import style
    ref, spot = env.style, env.ball_spot
    start(env, 0.0)
    def swing(phase, held=None):
        """Reward and gap of a foot that follows the recording, or stays where it was at `held`."""
        r = ref.at(torch.full((N,), held if held is not None else phase))
        foot = style.turn(env.shot_yaw, r["swing"]) + spot * torch.tensor([1.0, 1.0, 0.0])
        vel = style.turn(env.shot_yaw, r["swing_vel"]) * (held is None)
        s = dict(foot_pos=foot[:, None].expand(-1, 2, -1), foot_vel=vel[:, None].expand(-1, 2, -1), shot_yaw=env.shot_yaw,
                 time=torch.full((N,), style.CONTACT_AT + phase), kick_time=torch.zeros(N), kicked=torch.zeros(N, dtype=torch.bool))
        return [x.mean().item() for x in style.swing_reward(s, ref, spot, 1.0)]
    assert swing(0.0) == pytest.approx([sum(style.SWING_WEIGHTS), 0.0], abs=1e-2)
    assert swing(-1.0)[0] == 0.0 and swing(1.0)[0] == 0.0  # only during the swing
    reward, gap = swing(0.0, held=-0.4)
    assert reward < 0.05 * sum(style.SWING_WEIGHTS) and gap > 0.5
    assert ref.data["swing_vel"].norm(dim=-1).max() > 6.0  # the recorded swing is fast


def test_recorded_foot_matches_the_robot(env):
    """The swing is worked out from the recording alone, so check it against the simulator's own foot."""
    from g1fk import style
    start(env, 0.0)
    phase = (env.episode_length_buf - env.lead) * env.dt - style.CONTACT_AT
    want = style.turn(env.shot_yaw, env.style.at(phase)["swing"])
    want[:, :2] += env.ball_spot[:, :2]
    assert (env.foot_pos[:, 1] - want).norm(dim=-1).max() < 0.03


def test_a_swing_that_misses_the_ball_ends_the_attempt(env):
    from g1fk import style
    from g1fk.env import HIT_BY
    env.cfg["must_hit"] = 2.0
    try:
        due = env.lead + round((style.CONTACT_AT + HIT_BY) / env.dt)
        for before, ends in ((1, True), (3, False)):  # the next step is the one that decides, or an earlier one
            start(env, 0.0)
            env.episode_length_buf[:] = due - before
            env.max_speed[:] = torch.where(torch.arange(N) < N // 2, 0.0, 5.0)  # half of them hit the ball
            done = env.step(env.last_actions.clone())[2].bool()
            assert done[: N // 2].all() == ends
            assert not done[N // 2 :].any()
    finally:
        env.cfg["must_hit"] = 0.0


def test_there_is_ground_under_every_start(env):
    """The run-up from the furthest spot starts more than 20 m from the goal, where the ground once ended."""
    far = torch.stack((torch.full((env.num_envs,), env.cfg["dist_max"]), torch.linspace(-0.8, 0.8, env.num_envs)), -1)
    env._reset(torch.arange(env.num_envs), spot=far)
    env._refresh()
    for _ in range(15):
        env.k.step()
    env._refresh()
    print("feet at", [round(v, 2) for v in env.foot_pos[:, :, 2].min(-1).values.tolist()])
    assert env.foot_pos[:, :, 2].min() > 0.0
