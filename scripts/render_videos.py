"""Replays recorded kicks and renders the showcase clips with Genesis cameras, piped straight into ffmpeg.

    python scripts/render_videos.py                       # every position and camera, slow motion, two misses
    python scripts/render_videos.py --only center --views behind --seconds 1 --res 640 360 --workers 1   # quick look

Rendering replays recorded states, nothing is simulated here. Positions are shared out between worker processes.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TITLES = {"close": "Close, 2.3 m", "center": "Free kick, 18 m", "left_angle": "Free kick from the left, 19 m",
          "right_angle": "Free kick from the right, 19 m", "long_range": "Free kick, 20 m",
          "wide": "Free kick from wide left, 20 m", "top_corner": "Free kick at the top corner, 17 m",
          "top_corner_hit": "Free kick into the top corner, 17 m", "penalty_left": "Penalty, 11 m", "penalty_right": "Penalty, 11 m",
          "corner_left": "Free kick from the left corner of the box, 25 m",
          "corner_right": "Free kick from the right corner of the box, 25 m"}
VIEWS = ("behind", "side", "keeper", "overhead", "broadcast")
FONT = "/usr/share/fonts/truetype/ubuntu/UbuntuSans[wdth,wght].ttf"
ACCENT = (255, 122, 60)
FOV = 45  # degrees, vertical
KEEPER_FOVS = (45, 58, 70)  # the keeper view may need a wider lens; one camera is built for each
HIT = 0.3  # m from the target within which a kick may be called a top-corner shot
FPS = 50
HALF, BAR, DEEP = 3.66 + 0.06, 2.44 + 0.06, 2.0  # centre of the posts, of the crossbar, depth of the net, m


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--kicks", default="renders/kicks.npz")
    p.add_argument("--out", default="renders/clips")
    p.add_argument("--only", nargs="*", help="positions to render, or miss_1, miss_2")
    p.add_argument("--views", nargs="*", default=list(VIEWS))
    p.add_argument("--res", type=int, nargs=2, default=(1280, 720))
    p.add_argument("--seconds", type=float, default=7.0, help="longest clip; most end 0.9 s after the ball crosses")
    p.add_argument("--no-slow", action="store_true")
    p.add_argument("--misses", type=int, default=2, help="how many misses to render for the reel")
    p.add_argument("--stride", type=int, default=1, help="render every n-th frame only, for quick checks")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--shard", type=int, help=argparse.SUPPRESS)
    return p.parse_args()


class Kicks:
    """Recorded kicks plus the numbers shown on screen."""

    def __init__(self, path):
        self.k = dict(np.load(path, allow_pickle=False))
        self.names, self.dt = [str(n) for n in self.k["names"]], float(self.k["dt"])
        self.stayed_up = self.k["fell_at"] >= 10**6
        self.total = self.k["ball"].shape[1]

    def contact(self, e):
        return min(int(self.k["kick_step"][e]) * 4, self.total - 1)

    def spin(self, e):
        """Ball spin in rad/s just after it left the foot, from successive recorded orientations."""
        s = self.contact(e) + 8
        q = self.k["ball"][e, s:s + 9, 3:]
        dot = np.abs((q[1:] * q[:-1]).sum(-1)) / np.linalg.norm(q[1:], axis=-1) / np.linalg.norm(q[:-1], axis=-1)
        return float((2 * np.arccos(np.clip(dot, 0, 1))).mean() / self.dt) if len(dot) else 0.0

    def decided(self, e):
        """State index at which the result is clear: ball over the line, or stopped short of it."""
        ball, c = self.k["ball"][e], self.contact(e)
        over = np.flatnonzero(ball[:, 0] >= 0)
        if len(over):
            return int(over[0])
        # Stopped, or on its way back after hitting the frame.
        still = np.flatnonzero(np.diff(ball[c + 20:, 0]) / self.dt < 0.1)
        return c + 20 + int(still[0]) if len(still) else self.total - 1

    def flew(self, e):
        """Whether the ball crossed the line without touching the ground on the way."""
        c, over = self.contact(e), self.decided(e)
        return bool((self.k["ball"][e, c + 20:over, 2] > 0.13).all())

    def title(self, e, position):
        """A top corner is only claimed when this kick scored close to where it was aimed."""
        hit = position == "top_corner" and self.k["goal"][e] and self.k["error"][e] < HIT
        return TITLES[position + "_hit" if hit else position]

    def pick(self, misses):
        """Best clean goal per position (through the air, closest to its target among the faster half), then some honest misses."""
        k, chosen = self.k, []
        for i, name in enumerate(self.names):
            here = k["position"] == i
            ids = np.flatnonzero(here & k["goal"] & self.stayed_up)
            ids = np.array([e for e in ids if self.flew(e)] or ids, int)
            if len(ids):
                fast = ids[k["speed"][ids] >= np.median(k["speed"][ids])]
                chosen.append((name, name, int(fast[np.argmin(k["error"][fast])])))
            elif here.any():
                chosen.append((name, name, int(np.flatnonzero(here)[0])))
        missed = np.flatnonzero(~k["goal"] & (k["kick_step"] < 10**6))
        for j, e in enumerate(np.random.default_rng(0).permutation(missed)[:misses]):
            chosen.append((f"miss_{j + 1}", self.names[k["position"][e]], int(e)))
        return chosen


def fit(points, towards, up, res, box=(-0.92, 0.92, -0.9, 0.9)):
    """Closest camera looking along `towards` that keeps all points inside `box` (left, right, bottom, top; -1..1)."""
    f = np.array(towards, float) / np.linalg.norm(towards)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    ty = np.tan(np.radians(FOV / 2))
    tx = ty * res[0] / res[1]
    q = np.array(points, float)
    x, y, z = q @ r, q @ u, q @ f
    # A point projects to (x - cx) / (tx (z - cz)), so each side of the box is a line in (position, distance).
    # For a given distance the allowed centre is an interval; take the nearest distance where it is not empty.
    lo, hi = z.min() - 60, z.min() - 0.3
    for _ in range(60):
        cz = (lo + hi) / 2
        d = z - cz
        cx = (x - box[1] * tx * d).max(), (x - box[0] * tx * d).min()
        cy = (y - box[3] * ty * d).max(), (y - box[2] * ty * d).min()
        lo, hi = (cz, hi) if cx[0] <= cx[1] and cy[0] <= cy[1] else (lo, cz)
    d = z - lo
    cx = ((x - box[1] * tx * d).max() + (x - box[0] * tx * d).min()) / 2
    cy = ((y - box[3] * ty * d).max() + (y - box[2] * ty * d).min()) / 2
    pos = cx * r + cy * u + lo * f
    return pos, pos + f


def scene_points(ball, aim):
    """Corners of the space taken by the robot (including its swing) and by the goal."""
    b, d = np.array([*ball, 0.0]), np.array([*aim, 0.0])
    n = np.array([-d[1], d[0], 0.0])
    robot = [b + i * d + j * n + [0, 0, h] for i in (-1.0, 0.6) for j in (-0.5, 0.6) for h in (0.0, 1.4)]
    goal = [np.array([x, y, h]) for x in (0.0, DEEP) for y in (-HALF - 0.1, HALF + 0.1) for h in (0.0, BAR + 0.1)]
    return robot, goal


def keeper_camera(body, path, target, res):
    """Position, look-at point, up vector and field of view of a camera in or behind the goal.

    Searches for the spot where the robot looks largest while the robot, the target and the whole ball along its
    path (from the foot to the net) stay in frame, clear of the panel, with no post or crossbar in front of them.
    """
    box = (-0.93, 0.93, -0.93, 0.56)
    r = 0.13  # ball radius and a little air
    ball = np.vstack([path + o for o in ([0, r, 0], [0, -r, 0], [0, 0, r], [0, 0, -r], [r, 0, 0], [-r, 0, 0])])
    points, best = np.vstack([body, ball, target]), (-np.inf,)
    ys, zs = np.linspace(-5.5, 5.5, 45), np.linspace(0.3, 2.4, 8)
    spots = [(x, y, h) for x in (0.3, 0.9, 1.6) for y in ys[np.abs(ys) < HALF - 0.3] for h in zs[zs < 1.6]]
    spots += [(x, y, h) for x in (DEEP + 0.4, DEEP + 1.0, DEEP + 2.0) for y in ys for h in zs]
    for c in np.array(spots):
        near = np.linalg.norm(path - c, axis=1).min()
        if near < 0.6:
            continue
        # Where each line of sight passes the goal frame.
        ray = points - c
        blocked = np.zeros(len(points), bool)
        for y in (-HALF, HALF):
            t = np.clip(((np.array([0, y]) - c[:2]) * ray[:, :2]).sum(1) / (ray[:, :2] ** 2).sum(1), 0, 1)
            blocked |= (np.linalg.norm(c[:2] + t[:, None] * ray[:, :2] - [0, y], axis=1) < 0.12) & (t < 0.98)
        t = -c[0] / np.where(np.abs(ray[:, 0]) < 1e-6, 1e-6, ray[:, 0])
        blocked |= (t > 0) & (t < 0.98) & (np.abs(c[2] + t * ray[:, 2] - BAR) < 0.12) & (np.abs(c[1] + t * ray[:, 1]) < HALF + 0.06)
        unit = ray / np.linalg.norm(ray, axis=1, keepdims=True)
        for fov in KEEPER_FOVS:
            ty = np.tan(np.radians(fov / 2))
            tx = ty * res[0] / res[1]
            f = unit.min(0) + unit.max(0)
            for _ in range(5):  # turn until the points are centred in the free part of the frame
                f /= np.linalg.norm(f)
                r = np.cross(f, [0, 0, 1])
                r /= np.linalg.norm(r)
                u = np.cross(r, f)
                depth = np.maximum(unit @ f, 0.05)
                x, y = unit @ r / depth / tx, unit @ u / depth / ty
                dx, dy = (x.min() + x.max() - box[0] - box[1]) / 2, (y.min() + y.max() - box[2] - box[3]) / 2
                aim, f = f, f + np.clip(dx, -1, 1) * tx * r + np.clip(dy, -1, 1) * ty * u
            over = max(0, box[0] - x.min(), x.max() - box[1], box[2] - y.min(), y.max() - box[3])
            size = np.ptp(y[: len(body)])
            score = size - 5 * over - 4 * blocked.mean() - 0.004 * (fov - 45)
            if score > best[0]:
                best = score, c, c + aim, np.array([0.0, 0.0, 1.0]), fov, over, blocked.mean()
    if best[5] > 0.05 or best[6] > 0:
        print(f"keeper view: {best[5]:.2f} out of frame, {best[6]:.0%} blocked", flush=True)
    return best[1:5]


def slow_camera(body, ball, aim, res):
    """Side view of the contact with the whole robot below the panel."""
    d, right, z = np.array([*aim, 0.0]), np.array([aim[1], -aim[0], 0.0]), np.array([0.0, 0.0, 1.0])
    # The head must stay below the panel at the top left.
    return *fit(np.vstack([body, [*ball, 0.0]]), -right + 0.06 * d - 0.05 * z, z, res, (-0.95, 0.95, -0.93, 0.5)), z


def camera(view, ball, aim, res):
    """Camera position, look-at point and up vector for a ball start (x, y) and the unit direction of the shot."""
    b, d, z = np.array([*ball, 0.0]), np.array([*aim, 0.0]), np.array([0.0, 0.0, 1.0])
    right = np.array([d[1], -d[0], 0.0])
    robot, goal = scene_points(ball, aim)
    if view == "behind":
        return *fit(robot + goal, d - 0.19 * right - 0.22 * z, z, res, (-0.92, 0.92, -0.92, 0.58)), z
    if view == "side":  # from the side that sees into the goal mouth
        side = right if right[0] < 0.2 else -right
        return *fit(robot + goal, -(side - 0.45 * d) - 0.22 * z, z, res, (-0.95, 0.95, -0.85, 0.6)), z
    if view == "broadcast":  # high up beside the kick, with the penalty area in view
        area = [np.array([-x, y, 0.0]) for x in (0.0, 16.5) for y in (-12.0, 12.0)]
        return *fit(robot + goal + area, 0.8 * d - 0.6 * right - 0.55 * z, z, res, (-0.95, 0.95, -0.92, 0.55)), z
    if view == "overhead":  # the shot runs from left to right
        y = np.array([0.0, 1.0, 0.0])
        return *fit(robot + goal, -z, y, res, (-0.95, 0.95, -0.92, 0.6)), y
    raise ValueError(view)


def flight_camera(target, ball):
    """Low camera in front of the goal, across from the aimed corner, for the slow-motion flight."""
    y, z = target
    pos = np.array([0.55 * ball[0] - 0.3, 0.55 * ball[1] - 1.6 * np.sign(y), 0.6])
    return pos, np.array([0.0, 0.35 * y, 1.0]), np.array([0.0, 0.0, 1.0])


class Clip:
    def __init__(self, path, res, fps):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{res[0]}x{res[1]}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def add(self, frame):
        self.p.stdin.write(frame.tobytes())

    def close(self):
        self.p.stdin.close()
        assert self.p.wait() == 0


def font(size, weight="Medium"):
    f = ImageFont.truetype(FONT, size)
    f.set_variation_by_name(weight)
    return f


def overlay(frame, title, stats, tag):
    """Panel at the top left with (value, label, widest value) stats, and a quiet tag at the bottom left.

    The panel is sized for the widest values from the start, so it does not jump when a number appears.
    """
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img, "RGBA")
    s = img.height / 720
    px = lambda v: int(v * s)
    small, tiny, big = font(px(14)), font(px(13)), font(px(32), "SemiBold")
    title = title.upper()
    widths = [max(d.textlength(w, font=big), d.textlength(label, font=tiny)) for _, label, w in stats]
    inner = max(sum(widths) + px(26) * (len(stats) - 1), d.textlength(title, font=small))
    d.rounded_rectangle((px(24), px(24), px(64) + inner, px(136)), px(8), fill=(10, 10, 11, 215))
    d.text((px(44), px(38)), title, font=small, fill=(150, 150, 154))
    x = px(44)
    for (value, label, _), w in zip(stats, widths):
        colour = ACCENT if value == "GOAL" else (245, 245, 245) if value != "–" else (90, 90, 94)
        d.text((x, px(60)), value, font=big, fill=colour)
        d.text((x, px(104)), label, font=tiny, fill=(130, 130, 134))
        x += w + px(26)
    if tag:
        w = d.textlength(tag, font=small)
        d.rounded_rectangle((px(24), img.height - px(56), px(52) + w, img.height - px(24)), px(6), fill=(10, 10, 11, 215))
        d.text((px(38), img.height - px(49)), tag, font=small, fill=(160, 160, 164))
    return np.asarray(img)


def render(a, kicks, chosen):
    import torch

    import genesis as gs

    gs.init(backend=gs.gpu, precision="32", logging_level="error", performance_mode=True)
    from g1fk.scene import KickScene

    opponents = {}
    if "blockers" in kicks.k:
        opponents = dict(wall=int(kicks.k["wall"]), keeper=tuple(kicks.k["keeper"]) or None)
    scene = KickScene(1, visuals=True, randomizable=False, **opponents, cameras={
        str(fov): dict(res=tuple(a.res), pos=(-6, 0, 2), lookat=(0, 0, 0.5), fov=fov, far=120.0) for fov in KEEPER_FOVS})
    k, dt = kicks.k, kicks.dt
    t = lambda x: torch.from_numpy(np.asarray(x, np.float32)[None]).to(gs.device)
    rendered, started = 0, time.time()

    def frame(cam, e, step):
        nonlocal rendered
        rendered += 1
        scene.robot.set_qpos(t(k["robot"][e, step]))
        scene.ball.set_qpos(t(k["ball"][e, step]))
        scene.ball_skin.set_qpos(t(k["ball"][e, step]))
        y, z = k["target"][e]
        scene.target_ring.set_qpos(t([0.0, y, z, 0.7071, 0.0, 0.7071, 0.0]))
        for i, b in enumerate(b for group in scene.blockers for b in group.bodies):
            b.set_pos(t(k["blockers"][e, step, i, :3]))
            b.set_quat(t(k["blockers"][e, step, i, 3:]))
        scene.scene.visualizer.update(force=True)  # the state was set by hand, not by stepping
        return np.asarray(cam.render(antialiasing=True)[0]).reshape(a.res[1], a.res[0], 3)

    def body(e, steps):
        """Points around the robot's links at the given states, for framing."""
        out = []
        for s in steps:
            scene.robot.set_qpos(t(k["robot"][e, s]))
            links = scene.robot.get_links_pos()[0].cpu().numpy()
            out += [links + o for o in ([0.1, 0.1, 0], [-0.1, -0.1, 0], [0.1, -0.1, 0], [-0.1, 0.1, 0])]
            out.append(links[links[:, 2].argmax()][None] + [0, 0, 0.12])
        return np.vstack(out)

    index = []
    for label, position, e in chosen:
        start = k["ball"][e, 0, :2]
        aim = np.array([-start[0], k["target"][e, 0] - start[1]])
        aim /= np.linalg.norm(aim)
        saved = not k["goal"][e] and "keeper_touched" in k and k["keeper_touched"][e]
        result = ("SAVED" if kicks.stayed_up[e] else "SAVED, FELL") if saved else ("GOAL" if k["goal"][e] else "MISS") if kicks.stayed_up[e] else "FELL" if not k["goal"][e] else "GOAL, FELL"
        contact, decided = kicks.contact(e), kicks.decided(e)
        speed, spin = f"{k['speed'][e]:.1f} m/s", f"{kicks.spin(e) / (2 * np.pi):.1f} rev/s"

        def stats(s):
            struck = s >= contact + 16
            return [(f"{np.hypot(*start):.1f} m", "distance", "00.0 m"), (speed if struck else "–", "ball speed", "00.0 m/s"),
                    (spin if struck else "–", "spin", "0.0 rev/s"), (result if s >= decided else "–", "result", result)]

        def clip(name, cam_pose, states, tag, fps):
            pos, look, up, *fov = cam_pose
            cam = scene.cameras[str(fov[0] if fov else FOV)]
            cam.set_pose(pos=pos, lookat=look, up=up)
            c = Clip(Path(a.out) / f"{label}_{name}.mp4", a.res, fps)
            for s in list(states)[::a.stride]:
                c.add(overlay(frame(cam, e, s), kicks.title(e, position), stats(s), tag))
            c.close()

        end = min(kicks.total, decided + round(0.9 / dt), round(a.seconds / dt))
        every = round(1 / (FPS * dt))
        for view in a.views:
            if view == "keeper":
                path = k["ball"][e, contact:end if k["goal"][e] else min(end, decided + 10):4, :3]
                pose = keeper_camera(body(e, range(0, end, 20)), path, np.array([0.0, *k["target"][e]]), a.res)
            else:
                pose = camera(view, start, aim, a.res)
            clip(view, pose, range(0, end, every), "SIMULATED IN GENESIS", FPS)
        if not a.no_slow:
            slow = f"{every}X SLOW MOTION"
            window = range(max(0, contact - 70), min(kicks.total, contact + 40))
            clip("slow", slow_camera(body(e, window[::8]), start, aim, a.res), window, slow, FPS)
            if position == "top_corner":
                clip("flight", flight_camera(k["target"][e], start), range(contact, min(kicks.total, decided + 50)), slow, FPS)
        index.append(dict(label=label, position=position, env=e, goal=bool(k["goal"][e]), fell=not bool(kicks.stayed_up[e]),
                          title=kicks.title(e, position), speed=float(k["speed"][e]), spin_rad_s=kicks.spin(e), error=float(k["error"][e]),
                          target=k["target"][e].tolist(), cross=k["cross"][e].tolist()))
        print(json.dumps(index[-1]), flush=True)
    print(f"{rendered} frames, {(time.time() - started) / max(rendered, 1):.3f} s per frame", flush=True)
    return index


def main():
    a = parse()
    kicks, out = Kicks(a.kicks), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    chosen = [c for c in kicks.pick(a.misses) if not a.only or c[0] in a.only]
    if a.shard is None and a.workers > 1 and len(chosen) > 1:
        workers = [subprocess.Popen([sys.executable, *sys.argv, "--shard", str(i)], env={**os.environ, "G1FK_PROPS": str(i)})
                   for i in range(a.workers)]
        assert not any([w.wait() for w in workers]), "a render worker failed"
        parts = [out / f"index_{i}.json" for i in range(a.workers)]
        index = [row for f in parts for row in json.loads(f.read_text())]
        for f in parts:
            f.unlink()
    elif a.shard is None:
        index = render(a, kicks, chosen)
    else:
        (out / f"index_{a.shard}.json").write_text(json.dumps(render(a, kicks, chosen[a.shard::a.workers])))
        return
    order = [c[0] for c in chosen]
    (out / "index.json").write_text(json.dumps(sorted(index, key=lambda r: order.index(r["label"])), indent=1))


if __name__ == "__main__":
    main()
