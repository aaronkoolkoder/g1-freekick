"""Turns a recorded human kick, already fitted to a G1, into a 50 Hz reference in this project's 23-joint order.

    python scripts/make_reference.py CLIP.npz|CLIP.csv [--fps 30] [--foot left|right] [--contact SECONDS] [--out reference.npz]

CSV rows are root xyz, root quaternion xyzw, then 29 or 23 joints in Unitree's order. NPZ files follow BeyondMimic and
RoboNaldo: joint_pos in Isaac Lab's breadth-first order, body_pos_w and body_quat_w (wxyz) with the pelvis first.
Everything here runs on the CPU with NumPy; MuJoCo is used only for forward kinematics.
"""
import argparse
import re
from pathlib import Path

import numpy as np

MAIN = Path(__file__).resolve().parent.parent
DT = 0.02


def _table():
    """JOINTS from g1fk/scene.py without importing Genesis."""
    src = (MAIN / "g1fk/scene.py").read_text()
    scope = {}
    exec(src[src.index("_LEG = {"):src.index("STAND_HEIGHT")], scope)
    return scope["JOINTS"]


JOINTS = _table()
NAMES = list(JOINTS)
DEFAULT_Q = np.array([v[0] for v in JOINTS.values()])
SPEED_LIMIT = np.array([v[4] for v in JOINTS.values()])

_leg = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
_arm = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
_waist = ["waist_yaw", "waist_roll", "waist_pitch"]
SDK29 = [f"{n}_joint" for n in [f"left_{j}" for j in _leg] + [f"right_{j}" for j in _leg] + _waist
         + [f"left_{j}" for j in _arm] + [f"right_{j}" for j in _arm]]


def _breadth_first():
    """Isaac Lab numbers joints level by level: legs and waist start at the pelvis, arms hang below waist_pitch."""
    levels = {}
    for chain, depth in ((["left_" + j for j in _leg], 0), (["right_" + j for j in _leg], 0), (_waist, 0),
                         (["left_" + j for j in _arm], 3), (["right_" + j for j in _arm], 3)):
        for k, j in enumerate(chain):
            levels.setdefault(depth + k, []).append(f"{j}_joint")
    return [j for d in sorted(levels) for j in levels[d]]


ISAAC29 = _breadth_first()


# ---------------------------------------------------------------- quaternions, (w, x, y, z)
def qmul(a, b):
    w, x, y, z = np.moveaxis(a, -1, 0)
    W, X, Y, Z = np.moveaxis(b, -1, 0)
    return np.stack((w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y,
                     w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W), -1)


def qrot_inv(q, v):
    """World vectors v in the frame of q."""
    w, u = q[..., :1], -q[..., 1:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def yaw_of(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def yaw_quat(a):
    a = np.asarray(a, float)
    return np.stack((np.cos(a / 2), 0 * a, 0 * a, np.sin(a / 2)), -1)


def slerp(a, b, t):
    dot = (a * b).sum(-1, keepdims=True)
    b, dot = np.where(dot < 0, -b, b), np.abs(dot).clip(max=1.0)
    th = np.arccos(dot)
    s = np.sin(th)
    near = s < 1e-6
    s = np.where(near, 1.0, s)
    out = np.where(near, a + t * (b - a), (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / s)
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


# ---------------------------------------------------------------- the clip
class Clip:
    """fps, pos (T, 3), quat (T, 4), q (T, 23) and what was dropped on the way from 29 joints."""

    def __init__(self, fps, pos, quat, q, dropped=None, stored_feet=None):
        self.fps, self.pos, self.quat, self.q = float(fps), pos, quat, q
        self.dropped, self.stored_feet = dropped or {}, stored_feet

    def __len__(self):
        return len(self.q)


def load(path, fps=None):
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as d:  # allow_pickle stays off: the file comes from the internet
            d = {k: d[k] for k in d.files}
        names, q = ISAAC29, d["joint_pos"].astype(float)
        assert q.shape[1] == 29, f"expected 29 joints, got {q.shape[1]}"
        fps = fps or float(np.ravel(d["fps"])[0])
        pos, quat = d["body_pos_w"][:, 0].astype(float), d["body_quat_w"][:, 0].astype(float)
    else:
        rows = np.loadtxt(path, delimiter=",")
        pos, quat, q = rows[:, :3], rows[:, [6, 3, 4, 5]], rows[:, 7:]
        names = {29: SDK29, 23: NAMES}.get(q.shape[1])
        assert names, f"expected 29 or 23 joints, got {q.shape[1]}"
        assert fps, "a CSV does not store its frame rate, pass --fps"
    assert np.isfinite(q).all() and np.isfinite(pos).all() and np.isfinite(quat).all()
    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    assert np.abs(norm - 1).max() < 0.02, "root quaternions are not unit length: wrong columns?"
    dropped = {n: float(np.abs(q[:, i]).max()) for i, n in enumerate(names) if n not in NAMES}
    return Clip(fps, pos, quat / norm, q[:, [names.index(n) for n in NAMES]], dropped)


def resample(c, fps=1 / DT, slowdown=1.0):
    """Linear for positions and joints, slerp for the root. slowdown 1.2 plays the motion at 1/1.2 speed."""
    src = c.fps / slowdown
    t = np.arange(0, (len(c) - 1) / src + 1e-9, 1 / fps) * src
    i = np.minimum(t.astype(int), len(c) - 2)
    w = (t - i)[:, None]
    mix = lambda x: x[i] * (1 - w) + x[i + 1] * w
    return Clip(fps, mix(c.pos), slerp(c.quat[i], c.quat[i + 1], w), mix(c.q), c.dropped)


def mirror(c):
    """Left-footed to right-footed: reflect y, swap the sides, flip roll and yaw joints."""
    other = [n.replace("left", "#").replace("right", "left").replace("#", "right") for n in NAMES]
    sign = np.array([-1.0 if re.search("roll|yaw", n) else 1.0 for n in NAMES])
    return Clip(c.fps, c.pos * [1, -1, 1], c.quat * [1, -1, 1, -1], c.q[:, [NAMES.index(n) for n in other]] * sign, c.dropped)


_model = None


def feet(c):
    """World position of both ankle_roll links, (T, 2, 3), right foot second: the points g1fk/env.py tracks."""
    global _model
    import mujoco
    if _model is None:
        _model = mujoco.MjModel.from_xml_path(str(MAIN / "assets/g1/g1_kick.xml"))
    m, d = _model, mujoco.MjData(_model)
    adr = [m.joint(n).qposadr[0] for n in NAMES]
    root = m.joint("floating_base_joint").qposadr[0]
    ids = [m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
    out = np.zeros((len(c), 2, 3))
    for k in range(len(c)):
        d.qpos[root:root + 3], d.qpos[root + 3:root + 7], d.qpos[adr] = c.pos[k], c.quat[k], c.q[k]
        mujoco.mj_kinematics(m, d)
        out[k] = d.xpos[ids]
    return out


def joint_range():
    feet_model = _model
    if feet_model is None:
        feet(Clip(50, np.zeros((1, 3)), np.array([[1.0, 0, 0, 0]]), DEFAULT_Q[None]))
    r = np.array([_model.joint(n).range for n in NAMES])
    return r[:, 0], r[:, 1]


def find_contact(c, f):
    """(foot index, frame) of the fastest foot relative to the pelvis: a kick peaks at the ball, walking stays slower."""
    rel = np.gradient(f - c.pos[:, None], 1 / c.fps, axis=0)
    speed = np.linalg.norm(rel, axis=-1)
    kernel = np.ones(3) / 3  # one-frame glitches of the capture must not win
    speed = np.stack([np.convolve(speed[:, s], kernel, "same") for s in (0, 1)], 1)
    k, foot = np.unravel_index(speed.argmax(), speed.shape)
    return int(foot), int(k)


def check(c, f, contact, raw_q):
    """Limits are checked on the recorded frames, because resampling can hide a one-frame spike."""
    lo, hi = joint_range()
    dq = np.gradient(c.q, 1 / c.fps, axis=0)
    over = np.maximum(raw_q - hi, lo - raw_q)
    share = np.abs(dq).max(0) / SPEED_LIMIT
    kick_v = np.gradient(f[:, 1], 1 / c.fps, axis=0)
    stand = slice(max(contact - int(0.15 * c.fps), 0), contact + 1)
    return dict(
        worst_limit=(NAMES[int(over.max(0).argmax())], float(over.max())),
        worst_speed=(NAMES[int(share.argmax())], float(share.max())),
        slowdown_needed=float(max(1.0, share.max() / 0.9)),
        foot_speed=float(np.linalg.norm(kick_v[contact])),
        plant_slide=float(np.linalg.norm(np.ptp(f[stand, 0, :2], axis=0))),
        lowest_ankle=float(f[..., 2].min()),
        dropped_joints=c.dropped,
    )


def build(path, fps=None, foot=None, contact_s=None, before=0.6, after=1.2, blend=0.3, stand_yaw=-0.6, slowdown=None):
    """The whole chain. Returns the reference dict and a report.

    Time 0 is contact. The robot has no run-up, so the first `blend` seconds fade from its standing pose into the clip
    and the last ones fade back. Yaw is relative to the shot direction; feet are in the pelvis frame.
    """
    raw = load(path, fps)
    c = resample(raw)
    f = feet(c)
    side, k = find_contact(c, f)
    side = side if foot is None else ("left", "right").index(foot)
    k = k if contact_s is None else round(contact_s / DT)
    mirrored = side == 0
    if mirrored:
        c = mirror(c)
        f = feet(c)
    report = check(c, f, k, (mirror(raw) if mirrored else raw).q)
    slowdown = slowdown or 1.0
    if slowdown > 1.0:
        at = k * DT
        c = resample(mirror(resample(raw)) if mirrored else resample(raw), slowdown=slowdown)
        f, k = feet(c), round(at * slowdown / DT)
    v = np.gradient(f[:, 1], DT, axis=0)[k, :2]
    shot = np.arctan2(v[1], v[0])
    c.quat = qmul(np.broadcast_to(yaw_quat(-shot), c.quat.shape), c.quat)

    n0, n1 = round(before / DT), round(after / DT)
    idx = np.clip(np.arange(k - n0, k + n1 + 1), 0, len(c) - 1)
    t = np.arange(-n0, n1 + 1) * DT
    s = np.minimum((t + before) / blend, (after - t) / blend).clip(0, 1)
    s = (s * s * (3 - 2 * s))[:, None]
    stand_q = np.broadcast_to(DEFAULT_Q, (len(t), 23))
    q = stand_q * (1 - s) + c.q[idx] * s
    stand = np.broadcast_to(yaw_quat(stand_yaw), (len(t), 4))
    quat = slerp(stand, c.quat[idx], s)
    ref = Clip(1 / DT, np.zeros((len(t), 3)), quat, q)
    rel = qrot_inv(np.repeat(quat[:, None], 2, 1), feet(ref))
    down = qrot_inv(quat, np.broadcast_to([0.0, 0, -1], (len(t), 3)))
    out = dict(t=t, q=q, gravity=down, yaw=np.unwrap(yaw_of(quat)), feet=rel, height=c.pos[idx, 2])
    report.update(mirrored=mirrored, contact_s=k * DT, seconds=len(raw) / raw.fps, slowdown=slowdown,
                  peak_speed_share=float((np.abs(np.gradient(q, DT, axis=0)).max(0) / SPEED_LIMIT).max()))
    return {k_: np.asarray(v_, np.float32) for k_, v_ in out.items()}, report


SOLE = np.array([[x, y, -0.035] for x in (-0.05, 0.12) for y in (-0.03, 0.03)])  # lowest points of a foot, ankle frame


def lowest_sole(c, sides=("left", "right")):
    """Height of the lowest sole point of these feet in every frame."""
    import mujoco
    feet(c)  # loads the model
    m, d = _model, mujoco.MjData(_model)
    adr, root = [m.joint(n).qposadr[0] for n in NAMES], m.joint("floating_base_joint").qposadr[0]
    ids = [m.body(f"{s}_ankle_roll_link").id for s in sides]
    out = np.zeros(len(c))
    for k in range(len(c)):
        d.qpos[root:root + 3], d.qpos[root + 3:root + 7], d.qpos[adr] = c.pos[k], c.quat[k], c.q[k]
        mujoco.mj_kinematics(m, d)
        out[k] = min((d.xpos[i] + SOLE @ d.xmat[i].reshape(3, 3).T)[:, 2].min() for i in ids)
    return out


def lift_swing(clip, t, clear=0.05, start=-0.24, full=-0.10, end=0.0):
    """Bend the kicking leg so that the boot passes `clear` m above the ground on its way to the ball.

    The robot's leg is not that of the person in the recording: copied exactly, its toe goes 5 mm into the ground 0.04 s
    before contact, which stops the swing. The ankle keeps its place seen from above. Changes clip.q, returns the lift.
    """
    import mujoco
    m, d = _model, mujoco.MjData(_model)
    adr, root = [m.joint(n).qposadr[0] for n in NAMES], m.joint("floating_base_joint").qposadr[0]
    foot = m.body("right_ankle_roll_link").id
    leg = [NAMES.index(f"right_{n}_joint") for n in ("hip_pitch", "knee", "ankle_pitch")]

    def where(k, q):
        d.qpos[root:root + 3], d.qpos[root + 3:root + 7], d.qpos[adr] = clip.pos[k], clip.quat[k], q
        mujoco.mj_kinematics(m, d)
        return np.append(d.xpos[foot][:2], (d.xpos[foot] + SOLE @ d.xmat[foot].reshape(3, 3).T)[:, 2].min())

    ease = np.array([1.0, 1.0, 0.1])  # lift the leg rather than only the toe
    change = np.zeros((len(t), 3))
    for k in np.flatnonzero((t > start) & (t < end + 0.1)):
        q, first = clip.q[k].copy(), where(k, clip.q[k])
        u = np.clip((t[k] - start) / (full - start), 0, 1)
        goal = first.copy()
        goal[2] = max(first[2], clear * u * u * (3 - 2 * u))
        for _ in range(30):
            err = goal - where(k, q)
            J = np.empty((3, 3))
            for i, j in enumerate(leg):
                q[j] += 1e-4
                J[:, i] = (where(k, q) - (goal - err)) / 1e-4
                q[j] -= 1e-4
            q[leg] += np.clip(ease * (J.T @ np.linalg.solve(J * ease @ J.T + 1e-4 * np.eye(3), err)), -0.1, 0.1)
        change[k] = q[leg] - clip.q[k][leg]
    kernel = np.array([1, 2, 3, 2, 1]) / 9
    clip.q[:, leg] += np.column_stack([np.convolve(np.pad(x, 2), kernel, "valid") for x in change.T])
    return np.abs(change).max(0)


def build_runup(path, before=2.2, after=1.2, approach=0.35, reach=0.165, blend=0.3):
    """Reference that includes the steps to the ball, with everything needed to start an episode in the middle of it.

    The recorded run-up is straight. Turning the whole motion by `approach` rad to the right of the shot gives the
    slanted run-up of a right-footed finesse shot, opens the boot by the same angle and slides no foot. Positions are
    relative to the ball in the shot frame (x towards the target, y to the left); `reach` is the distance from the right
    ankle to the centre of the ball at contact. Pelvis height is corrected so that the lower foot is always on the
    ground: the capture drifts upwards by about 5 cm.
    """
    ref, report = build(path, before=before, after=after, blend=blend, stand_yaw=-0.17)
    c = resample(load(path))
    k = round(report["contact_s"] / DT)
    idx = np.clip(np.arange(k - round(before / DT), k + round(after / DT) + 1), 0, len(c) - 1)
    f = feet(c)
    v = np.gradient(f[:, 1], DT, axis=0)[k, :2]
    turn = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    path_xy = (c.pos[idx, :2] - f[k, 1, :2]) @ turn(-np.arctan2(v[1], v[0]) - approach).T - [reach, 0.0]
    # Full orientation from the tilt and heading that build() blended.
    g, yaw = ref["gravity"].astype(float), ref["yaw"].astype(float) - approach
    roll, pitch = np.arctan2(-g[:, 1], -g[:, 2]), np.arctan2(g[:, 0], np.hypot(g[:, 1], g[:, 2]))
    axis = lambda a, i: np.stack([np.cos(a / 2)] + [np.sin(a / 2) * (j == i) for j in range(3)], -1)
    quat = qmul(qmul(yaw_quat(yaw), axis(pitch, 1)), axis(roll, 0))
    clip = Clip(1 / DT, np.zeros((len(idx), 3)), quat, ref["q"].astype(float))
    t = ref["t"]
    # From the moment the left foot is planted until the kicking foot is back down, the left foot alone carries the robot.
    height = -np.where((t > -0.14) & (t < 0.7), lowest_sole(clip, ("left",)), lowest_sole(clip))
    height = np.convolve(np.pad(height, 2, "edge"), np.ones(5) / 5, "valid")
    pos = clip.pos = np.column_stack((path_xy, height))
    lifted = lift_swing(clip, t)
    ref["q"] = clip.q
    ref["feet"] = qrot_inv(np.repeat(quat[:, None], 2, 1), feet(clip) - pos[:, None])
    swing = (t > -0.12) & (t < 0.3)
    report.update(lifted=lifted, swing_clearance=lowest_sole(clip, ("right",))[swing].min())
    dq = np.gradient(clip.q, DT, axis=0)
    step = qmul(quat[2:], quat[:-2] * [1, -1, -1, -1])
    step *= np.sign(step[:, :1])
    ang = np.pad(2 * step[:, 1:] / (2 * DT), ((1, 1), (0, 0)), "edge")  # world frame
    out = dict(ref, yaw=yaw, path=pos, quat=quat, dq=dq, vel=np.gradient(pos, DT, axis=0), ang=ang)
    report.update(approach=approach, start=pos[0], height=(height.min(), height.max()), top_speed=np.hypot(*out["vel"][:, :2].T).max())
    return {k_: np.asarray(v_, np.float32) for k_, v_ in out.items()}, report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clip")
    p.add_argument("--fps", type=float)
    p.add_argument("--foot", choices=("left", "right"))
    p.add_argument("--contact", type=float, help="contact time in s, default: fastest foot")
    p.add_argument("--slowdown", type=float)
    p.add_argument("--runup", type=float, metavar="ANGLE", help="include the steps to the ball, approaching at this angle, rad")
    p.add_argument("--out", default="assets/motion/reference.npz")
    a = p.parse_args()
    if a.runup is None:
        ref, report = build(a.clip, a.fps, a.foot, a.contact, slowdown=a.slowdown)
    else:
        ref, report = build_runup(a.clip, approach=a.runup)
    for name, value in report.items():
        print(f"{name:18s} {value}")
    np.savez(a.out, **ref)
