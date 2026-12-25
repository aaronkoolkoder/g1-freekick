"""Replays recorded kicks and renders the showcase clips with Genesis cameras, piped straight into ffmpeg.

    python scripts/render_videos.py                       # one clip per position and camera, plus slow motion
    python scripts/render_videos.py --only center --views behind --seconds 1   # quick look
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import genesis as gs

TITLES = {"close": "Close, 2.3 m", "center": "Centre, 4 m", "left_angle": "Left angle, 4.5 m at 35°", "right_angle": "Right angle, 4.5 m at 35°",
          "long_range": "Long range, 7 m", "tight_angle": "Tight angle, 2.5 m at 60°"}
VIEWS = ("behind", "side", "keeper", "overhead")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

p = argparse.ArgumentParser()
p.add_argument("--kicks", default="renders/kicks.npz")
p.add_argument("--out", default="renders/clips")
p.add_argument("--only", nargs="*")
p.add_argument("--views", nargs="*", default=list(VIEWS))
p.add_argument("--res", type=int, nargs=2, default=(1280, 720))
p.add_argument("--fps", type=int, default=50)
p.add_argument("--seconds", type=float, default=3.0)
p.add_argument("--no-slow", action="store_true")
p.add_argument("--misses", type=int, default=2, help="how many misses to render for the reel")
a = p.parse_args()

k = np.load(a.kicks, allow_pickle=False)
names, dt = [str(n) for n in k["names"]], float(k["dt"])
stayed_up = k["fell_at"] >= 10**6


def pick():
    """Best clean goal per position (closest to its target among the faster half), then some honest misses."""
    chosen = []
    for i, name in enumerate(names):
        if a.only and name not in a.only:
            continue
        ids = np.flatnonzero((k["position"] == i) & k["goal"] & stayed_up)
        if not len(ids):
            ids = np.flatnonzero((k["position"] == i) & k["goal"])
        if len(ids):
            fast = ids[k["speed"][ids] >= np.median(k["speed"][ids])]
            chosen.append((name, name, int(fast[np.argmin(k["error"][fast])])))
        else:
            chosen.append((name, name, int(np.flatnonzero(k["position"] == i)[0])))
    if not a.only:
        missed = np.flatnonzero(~k["goal"] & (k["kick_step"] < 10**6))
        rng = np.random.default_rng(0)
        for j, e in enumerate(rng.permutation(missed)[: a.misses]):
            chosen.append((f"miss_{j + 1}", names[k["position"][e]], int(e)))
    return chosen


def camera(view, ball, aim):
    """Camera position and look-at point for a ball start (x, y) and the unit direction of the shot."""
    b, d = np.array([*ball, 0.0]), np.array([*aim, 0.0])
    side = np.array([d[1], -d[0], 0.0])
    if view == "behind":
        return b - 3.2 * d + 0.9 * side + [0, 0, 1.55], b + 1.5 * d + [0, 0, 0.45]
    if view == "side":
        return b + 0.4 * d + 3.0 * side + [0, 0, 0.8], b + 0.3 * d + [0, 0, 0.55]
    if view == "keeper":
        return np.array([0.7, 0.15 * b[1], 0.95]), b + [0, 0, 0.55]
    mid = 0.5 * b
    height = max(5.0, 1.35 * np.linalg.norm(b))
    return mid + [-0.01, 0, height], mid


class Clip:
    def __init__(self, path, res, fps):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{res[0]}x{res[1]}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def add(self, frame):
        self.p.stdin.write(frame.tobytes())

    def close(self):
        self.p.stdin.close()
        assert self.p.wait() == 0


def caption(frame, left, right):
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img, "RGBA")
    s = img.height / 720
    font = ImageFont.truetype(FONT, int(26 * s))
    y = img.height - int(58 * s)
    d.rectangle((0, y - int(10 * s), img.width, img.height), fill=(8, 14, 20, 175))
    d.text((int(28 * s), y), left, font=font, fill=(255, 255, 255))
    d.text((img.width - int(28 * s), y), right, font=font, fill=(255, 208, 90), anchor="ra")
    return np.asarray(img)


gs.init(backend=gs.gpu, precision="32", logging_level="error", performance_mode=True)
from g1fk.scene import KickScene

scene = KickScene(1, visuals=True, randomizable=False,
                  cameras={"cam": dict(res=tuple(a.res), pos=(-6, 0, 2), lookat=(0, 0, 0.5), fov=45, far=60.0)})
cam = scene.cameras["cam"]


def frame(e, step):
    scene.robot.set_qpos(torch.from_numpy(k["robot"][e, step][None]).to(gs.device))
    scene.ball.set_qpos(torch.from_numpy(k["ball"][e, step][None]).to(gs.device))
    scene.scene.visualizer.update(force=True)  # the state was set by hand, not by stepping
    rgb = np.asarray(cam.render(antialiasing=True)[0])
    return rgb.reshape(a.res[1], a.res[0], 3)


index = []
total = k["robot"].shape[1]
for label, position, e in pick():
    start = k["ball"][e, 0, :2]
    aim = np.array([-start[0], k["target"][e, 0] - start[1]])
    aim /= np.linalg.norm(aim)
    result = "GOAL" if k["goal"][e] else "MISS"
    if not stayed_up[e]:
        result += ", fell"
    text = (TITLES[position], f"{k['speed'][e]:.1f} m/s   {result}")
    contact = int(k["kick_step"][e]) * 4 if k["kick_step"][e] < 10**6 else 0
    for view in a.views:
        pos, look = camera(view, start, aim)
        cam.set_pose(pos=pos, lookat=look, up=(1.0, 0.0, 0.0) if view == "overhead" else (0.0, 0.0, 1.0))
        clip = Clip(Path(a.out) / f"{label}_{view}.mp4", a.res, a.fps)
        for s in range(0, min(total, int(a.seconds / dt)), round(1 / (a.fps * dt))):
            clip.add(caption(frame(e, s), *text))
        clip.close()
    if not a.no_slow:
        toward = np.array([*aim, 0.0])
        b = np.array([*start, 0.0])
        side = np.array([aim[1], -aim[0], 0.0])
        cam.set_pose(pos=b + 1.25 * side + 0.25 * toward + [0, 0, 0.42], lookat=b - 0.05 * toward + [0, 0, 0.25])
        clip = Clip(Path(a.out) / f"{label}_slow.mp4", a.res, a.fps)
        for s in range(max(0, contact - 70), min(total, contact + 50)):
            clip.add(caption(frame(e, s), text[0], f"{1 / (a.fps * dt):.0f}x slow motion"))
        clip.close()
    index.append(dict(label=label, position=position, env=e, goal=bool(k["goal"][e]), fell=not bool(stayed_up[e]),
                      speed=float(k["speed"][e]), error=float(k["error"][e])))
    print(index[-1], flush=True)
(Path(a.out) / "index.json").write_text(json.dumps(index, indent=1))
