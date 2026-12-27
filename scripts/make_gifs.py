"""Turns rendered clips into the README GIFs and one video per corner of the penalty area (CPU only).

    python scripts/make_gifs.py --clips renders/final/clips renders/corners/clips
"""
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GIFS = ("corner_left_behind", "corner_right_behind", "corner_left_side", "corner_right_keeper", "corner_left_slow", "wide_behind")
VIEWS = ("behind", "side", "keeper", "broadcast", "slow")


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True, stdin=subprocess.DEVNULL)


def gif(clip, target):
    """640 x 360 at 25 fps; the last frame stays for a second so that the result can be read."""
    ffmpeg("-i", clip, "-vf", "fps=25,scale=640:-1:flags=lanczos,tpad=stop_mode=clone:stop_duration=1,split[a][b];"
           "[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", target)


def video(clips, target):
    inputs = [x for c in clips for x in ("-i", c)]
    ffmpeg(*inputs, "-filter_complex", f"concat=n={len(clips)}:v=1[v]", "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", 20, "-pix_fmt", "yuv420p", "-movflags", "+faststart", target)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+", default=["renders/final/clips", "renders/final/corners"])
    p.add_argument("--out", default="media")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = {f.stem: f for d in a.clips for f in Path(d).glob("*.mp4")}
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(gif, clips[n], out / f"{n}.gif") for n in GIFS]
        jobs += [pool.submit(video, [clips[f"{c}_{v}"] for v in VIEWS], out / f"{c}.mp4") for c in ("corner_left", "corner_right")]
        for j in jobs:
            j.result()
    for f in [*(out / f"{n}.gif" for n in GIFS), out / "corner_left.mp4", out / "corner_right.mp4"]:
        print(f"{f.name:28s} {f.stat().st_size / 1e6:5.2f} MB")
