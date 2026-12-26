"""All motion here is SYNTHETIC (sine curves made up below). No recorded human motion is used or included."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import make_reference as C
from g1fk import style as T

CONTACT = 2.0


def synthetic(fps=30, side="right", heading=0.7):
    """A made-up 29-joint kick: back-swing and fast hip and knee motion peaking at CONTACT."""
    t = np.arange(0, 4, 1 / fps)
    q = np.zeros((len(t), 29))
    put = lambda n, v: q.__setitem__((slice(None), C.SDK29.index(f"{n}_joint")), v)
    for n, d in zip(C.NAMES, C.DEFAULT_Q):
        put(n.removesuffix("_joint"), d)
    swing = np.tanh((t - CONTACT) / 0.12) * np.exp(-((t - CONTACT) / 0.5) ** 2)
    put(f"{side}_hip_pitch", -0.2 - 0.8 * swing)
    put(f"{side}_knee", 0.6 - 0.5 * swing)
    sign = 1 if side == "left" else -1
    put(f"{side}_hip_roll", sign * 0.2)
    put(f"{side}_hip_yaw", sign * 0.5 * np.exp(-((t - CONTACT) / 0.4) ** 2))
    put("waist_yaw", -sign * 0.3 * swing)
    put("waist_pitch", 0.1)
    pos = np.stack((0.2 * t, 0 * t, 0 * t + 0.78), 1)
    c, s = np.cos(heading), np.sin(heading)
    pos = np.stack((c * pos[:, 0], s * pos[:, 0], pos[:, 2]), 1)
    return t, pos, np.repeat(C.yaw_quat(heading)[None], len(t), 0), q


@pytest.fixture
def files(tmp_path):
    def make(kind, **kw):
        fps = kw.get("fps", 30)
        t, pos, quat, q = synthetic(**kw)
        path = tmp_path / f"SYNTHETIC_{kind}"
        if kind == "csv":
            np.savetxt(path.with_suffix(".csv"), np.hstack((pos, quat[:, [1, 2, 3, 0]], q)), delimiter=",")
            return path.with_suffix(".csv")
        body = np.zeros((len(t), 30, 3)); body[:, 0] = pos
        bq = np.zeros((len(t), 30, 4)); bq[:, 0] = quat
        np.savez(path.with_suffix(".npz"), fps=[fps], joint_pos=q[:, [C.SDK29.index(n) for n in C.ISAAC29]], body_pos_w=body, body_quat_w=bq)
        return path.with_suffix(".npz")
    return make


def test_joint_orders_hold_the_same_names():
    assert len(C.NAMES) == 23 and set(C.NAMES) < set(C.SDK29) and sorted(C.ISAAC29) == sorted(C.SDK29)
    assert C.ISAAC29[:6] == [f"{n}_joint" for n in ("left_hip_pitch", "right_hip_pitch", "waist_yaw", "left_hip_roll", "right_hip_roll", "waist_roll")]


def test_csv_and_npz_give_the_same_clip(files):
    a, b = C.load(files("csv"), 30), C.load(files("npz"))
    assert np.allclose(a.q, b.q) and np.allclose(a.pos, b.pos) and np.allclose(a.quat, b.quat)
    assert a.dropped["waist_pitch_joint"] == pytest.approx(0.1)


def test_resampling_keeps_length_and_unit_quaternions(files):
    a = C.load(files("csv"), 30)
    b = C.resample(a)
    assert abs((len(b) - 1) / 50 - (len(a) - 1) / 30) < 0.02
    assert np.allclose(np.linalg.norm(b.quat, axis=1), 1)
    k = np.arange(0, len(b), 5)  # every 0.1 s both have a frame
    assert np.allclose(b.q[k], a.q[k * 3 // 5], atol=1e-6)


def test_mirror_reflects_the_feet_and_undoes_itself(files):
    a = C.resample(C.load(files("csv"), 30))
    m = C.mirror(a)
    assert np.allclose(C.mirror(m).q, a.q)
    assert np.allclose(C.feet(m), C.feet(a)[:, ::-1] * [1, -1, 1], atol=1e-3)


@pytest.mark.parametrize("side", ["left", "right"])
def test_contact_foot_and_shot_direction(files, side):
    ref, rep = C.build(files("npz", side=side))
    assert rep["mirrored"] == (side == "left")
    assert abs(rep["contact_s"] - CONTACT) <= 0.04
    k = int(np.argmin(np.abs(ref["t"])))
    assert abs(ref["yaw"][k]) < 0.5  # the made-up shot goes roughly where the pelvis faces
    assert np.allclose(ref["q"][0], C.DEFAULT_Q, atol=1e-6) and np.allclose(ref["q"][-1], C.DEFAULT_Q, atol=1e-6)


def test_left_and_right_kicks_become_the_same_reference(files):
    a, _ = C.build(files("npz", side="left", heading=-0.7))
    b, _ = C.build(files("npz", side="right", heading=0.7))
    for k in a:
        assert np.allclose(a[k], b[k], atol=5e-3), k


def test_limits_are_reported(files):
    path = files("csv")
    rows = np.loadtxt(path, delimiter=",")
    knee = 7 + C.SDK29.index("right_knee_joint")
    rows[60:63, knee] = [0.0, 3.2, 0.0]
    np.savetxt(path, rows, delimiter=",")
    _, rep = C.build(path, 30, contact_s=2.0, foot="right")
    assert rep["worst_limit"][0] == "right_knee_joint" and rep["worst_limit"][1] > 0.2
    assert rep["worst_speed"][0] == "right_knee_joint" and rep["slowdown_needed"] > 1


def perfect(ref, phase, contact_at=0.56, shot_yaw=0.4):
    """Robot states that follow the reference exactly, turned towards an arbitrary shot."""
    r = ref.at(phase)
    kicked = phase > 0
    g, yaw = r["gravity"], r["yaw"] + shot_yaw
    roll, pitch = torch.atan2(-g[:, 1], -g[:, 2]), torch.atan2(g[:, 0], (g[:, 1] ** 2 + g[:, 2] ** 2).sqrt())
    cr, sr, cp, sp, cy, sy = *(f(a / 2) for a in (roll, pitch, yaw) for f in (torch.cos, torch.sin)),
    quat = torch.stack((cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy), -1)
    inv = torch.cat((quat[:, :1], -quat[:, 1:]), -1)
    base = torch.tensor([-4.0, 1.0, 0.78]).expand(len(phase), 3)
    foot = T.rotate_inverse(inv[:, None].expand(-1, 2, -1), r["feet"]) + base[:, None]
    return dict(q=r["q"].clone(), base_pos=base, base_quat=quat, gravity=g, foot_pos=foot, shot_yaw=torch.full_like(phase, shot_yaw),
                time=torch.where(kicked, 0.7 + phase, phase + contact_at), kick_time=torch.full_like(phase, 0.7), kicked=kicked)


def test_reward_is_full_for_perfect_tracking_and_drops_with_error(files):
    ref = T.Reference(C.build(files("npz"))[0])
    w = torch.tensor(list(T.TRACKING.values()))
    s = perfect(ref, torch.tensor([-0.5, -0.31, -0.1, 0.0, 0.05, 0.4, 1.0]))
    total, terms = T.tracking_rewards(s, ref, w, 0.02)
    assert torch.allclose(terms, (w * 0.02).expand_as(terms), rtol=1e-3)
    last = total
    for e in (0.1, 0.3, 0.8):
        now = T.tracking_rewards({**s, "q": s["q"] + e, "shot_yaw": s["shot_yaw"] + e, "foot_pos": s["foot_pos"] + e / 4}, ref, w, 0.02)[0]
        assert (now < last).all()
        last = now


def test_kicking_leg_is_free_at_contact(files):
    ref = T.Reference(C.build(files("npz"))[0])
    w = torch.tensor(list(T.TRACKING.values()))
    s = perfect(ref, torch.tensor([-0.4, 0.0]))
    s["q"][:, T.RIGHT_LEG] += 0.4
    joints = T.tracking_rewards(s, ref, w, 0.02)[1][:, 0] / (w[0] * 0.02)
    assert joints[1] > joints[0] + 0.15


def test_waits_for_a_late_kick_but_not_forever(files):
    ref = T.Reference(C.build(files("npz"))[0])
    no, yes = torch.tensor([False]), torch.tensor([True])
    assert ref.phase(torch.tensor([1.5]), torch.tensor([0.0]), no).item() == 0.0
    assert ref.phase(torch.tensor([1.5]), torch.tensor([1.2]), yes).item() == pytest.approx(0.3)
    s = perfect(ref, torch.tensor([0.5]))
    s["time"] = torch.tensor([3.0])  # kicked long ago: the reference has ended in the standing pose, which stays the goal
    s["kicked"] = yes
    assert T.tracking_rewards(s, ref, torch.ones(4), 0.02)[0].item() > 0
    assert torch.allclose(ref.at(torch.tensor([9.0]))["q"][0], torch.tensor(C.DEFAULT_Q, dtype=torch.float32), atol=1e-4)
    s["kicked"] = no  # never kicked: standing around must not collect style rewards
    assert T.tracking_rewards(s, ref, torch.ones(4), 0.02)[0].item() == 0


def test_technique_wants_the_chest_over_the_ball():
    from g1fk import style

    ref = type("R", (), {"phase": staticmethod(lambda time, kick_time, kicked: time)})
    a = torch.deg2rad(torch.tensor([-3.0, -21.0, -12.0, -21.0, -3.0]))  # lean towards the target
    yaw = torch.tensor([0.0, 0.7, -1.2, 2.0, 0.3])
    # A turn about the axis to the left of the shot, then about the vertical: leaning towards +x tips the head to the target.
    c, s, hc, hs = (yaw / 2).cos(), (yaw / 2).sin(), (a / 2).cos(), (a / 2).sin()
    quat = torch.stack((c * hc, -s * hs, c * hs, s * hc), -1)
    assert torch.allclose(style.lean(quat, yaw), a, atol=1e-5)
    spot = torch.tensor([[-8.0, 1.0, 0.11]]).repeat(5, 1)
    behind = torch.tensor([0.10, 0.17, 0.10, 0.17, 0.10])
    foot = torch.zeros(5, 2, 3)
    foot[:, 0, 0] = spot[:, 0] - behind * yaw.cos() - 0.2 * yaw.sin()
    foot[:, 0, 1] = spot[:, 1] - behind * yaw.sin() + 0.2 * yaw.cos()
    assert torch.allclose(style.plant_behind(foot, spot, yaw), behind, atol=1e-5)
    state = dict(time=torch.tensor([0.0, 0.0, 0.0, 0.0, 0.2]), kick_time=None, kicked=None, base_quat=quat, foot_pos=foot, shot_yaw=yaw)
    r = style.technique_reward(state, ref, spot, torch.tensor([False, False, True, True, False]), 0.02)
    full = 0.02 * sum(style.TECHNIQUE_WEIGHTS)
    assert torch.allclose(r[[0, 2]], torch.full((2,), full)) and r[1] < 0.2 * full and r[1] < r[3] < 0.6 * full and r[4] == 0
