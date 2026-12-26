"""Cuts the rendered clips into the highlight reel, one short video per position and the README GIF (CPU only).

    python scripts/make_reel.py                          # renders/clips -> media/
    python scripts/make_reel.py --eval docs/data/eval_set_pieces.json   # adds the measured goal rates to the closing card
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render_videos import ACCENT, FPS, Clip, font

p = argparse.ArgumentParser()
p.add_argument("--clips", default="renders/clips")
p.add_argument("--out", default="media")
p.add_argument("--eval", help="JSON with the results of free kicks from outside the box and of penalties")
a = p.parse_args()
clips, out, res = Path(a.clips), Path(a.out), (1280, 720)
out.mkdir(parents=True, exist_ok=True)

# Every position is seen from several sides; a slow replay follows the live kick.
REEL = ["center_broadcast", "center_behind", "center_slow", "left_angle_behind", "left_angle_side", "right_angle_behind", "right_angle_slow",
        "long_range_behind", "long_range_overhead", "wide_behind", "wide_broadcast", "penalty_left_behind", "penalty_left_keeper",
        "penalty_right_side", "penalty_right_slow", "miss_1_behind", "miss_2_behind",
        "top_corner_behind", "top_corner_slow", "top_corner_flight"]


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True, stdin=subprocess.DEVNULL)


def seconds(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL)
    return float(r.stdout)


def card(path, title, lines, length):
    """Plain dark card with a faint grid, matching the set."""
    img = Image.new("RGB", res, (24, 24, 26))
    d = ImageDraw.Draw(img)
    for x in range(0, res[0], 80):
        d.line((x, 0, x, res[1]), fill=(34, 34, 37))
    for y in range(0, res[1], 80):
        d.line((0, y, res[0], y), fill=(34, 34, 37))
    d.rectangle((120, 262, 126, 330), fill=ACCENT)
    d.text((150, 258), title, font=font(60, "SemiBold"), fill=(245, 245, 245))
    for i, line in enumerate(lines):
        d.text((152, 350 + 40 * i), line, font=font(26), fill=(160, 160, 164))
    c = Clip(path, res, FPS)
    for _ in range(round(length * FPS)):
        c.add(np.asarray(img))
    c.close()


def join(files, target):
    """Hard cuts, one encode, so odd inputs still give a uniform 1280x720 50 fps file."""
    inputs = [x for f in files for x in ("-i", f)]
    chain = "".join(f"[{i}:v]scale={res[0]}:{res[1]},fps={FPS},setsar=1[v{i}];" for i in range(len(files)))
    chain += "".join(f"[v{i}]" for i in range(len(files))) + f"concat=n={len(files)}:v=1[v]"
    ffmpeg(*inputs, "-filter_complex", chain, "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast", "-crf", 20,
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", target)


index = {r["label"]: r for r in json.loads((clips / "index.json").read_text())}
have = [clips / f"{n}.mp4" for n in REEL if (clips / f"{n}.mp4").exists() and n.rsplit("_", 1)[0] in index]
missing = [n for n in REEL if clips / f"{n}.mp4" not in have]
if missing:
    print("not rendered, left out:", ", ".join(missing))

card(clips / "card_open.mp4", "Unitree G1 free kicks", ["One learned policy, simulated in Genesis", "The orange ring is where it was asked to aim"], 2.5)
misses = sum(r["label"].startswith("miss") for r in index.values())
closing = [f"Shown: a well-struck goal from each spot, and {misses} {'miss' if misses == 1 else 'misses'} picked at random"]
if a.eval:
    e = json.loads(Path(a.eval).read_text())
    f, k = e["free_kicks"], e["penalties"]
    closing = [f"{100 * f['goal']:.0f}% of {f['attempts']:,} free kicks from outside the box went in",
               f"{100 * k['goal']:.0f}% of {k['attempts']:,} penalties went in", "The goal is always empty", *closing]
card(clips / "card_close.mp4", "Unitree G1 free kicks", closing, 3.5)
join([clips / "card_open.mp4", *have, clips / "card_close.mp4"], out / "highlights.mp4")

for label, r in index.items():
    files = [clips / f"{label}_{v}.mp4" for v in ("behind", "broadcast", "side", "keeper", "overhead", "slow", "flight")]
    join([f for f in files if f.exists()], out / f"{label}.mp4")

gif = [f for f in (clips / "center_behind.mp4", clips / "top_corner_flight.mp4", clips / "center_slow.mp4") if f.exists()][:2]
for width, fps in ((640, 25), (560, 20), (480, 16), (400, 12)):
    join(gif, clips / "gif.mp4")
    ffmpeg("-i", clips / "gif.mp4", "-vf", f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];"
           "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", out / "freekick.gif")
    if (out / "freekick.gif").stat().st_size < 8e6:
        break
for f in sorted(out.iterdir()):
    print(f"{f.name:20s} {f.stat().st_size / 1e6:6.2f} MB", f"{seconds(f):6.1f} s")
print(f"total {sum(f.stat().st_size for f in out.iterdir()) / 1e6:.1f} MB")
