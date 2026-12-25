"""Writes the reward tables in docs/ENVIRONMENT.md from core.REWARDS, so weights and terms cannot go stale. No GPU needed.

    python scripts/reward_table.py            # rewrite the part between the markers
    python scripts/reward_table.py --check    # only say whether it is up to date
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from g1fk import core

DOC, START, END = ROOT / "docs/ENVIRONMENT.md", "<!-- rewards: written by scripts/reward_table.py -->\n", "<!-- end of rewards -->"
num = lambda x: f"{x:.10f}".rstrip("0").rstrip(".")
MEANING = {
    "alive": "constant",
    "upright": "body not tilted",
    "height": f"(pelvis height below {core.STAND_Z} m)²",
    "approach": "before the kick: right foot within 20 cm of the ball, fading beyond that",
    "swing": "before the kick: `approach` x right foot speed towards the target, full at 4 m/s",
    "dawdle": f"ball not kicked after {core.DAWDLE_AFTER} s",
    "stance": "after the kick: both feet on the ground and the body still",
    "pose": "joints close to the default pose; only 30% counts before the kick",
    "action_rate": "mean squared change in action",
    "joint_vel": "sum of squared joint speeds",
    "torque": "sum of squared torques",
    "joint_limit": "past 95% of a joint's range, or over 90% of its speed limit",
    "foot_slip": "squared sliding speed of a foot that is on the ground",
    "recover": "after the kick: feet back together, full when they are within 0.3 m of each other, nothing from 0.8 m",
    "arms": f"sum of squared distances of the {core.NUM_JOINTS - core.FIRST_ARM} arm joints from the relaxed pose",
    "joint_acc": "sum of squared changes in joint speed from one step to the next",
    "shot_speed": f"ball speed towards the target, full at {num(core.SPEED_REF)} m/s, falling again above {core.SPEED_SOFT_MAX} m/s (technique over power)",
    "shot_aim": "predicted crossing point: average of `close` for the sideways and the height error",
    "inside": f"struck with the inside of the right boot, full at a cosine of {core.INSIDE_FULL}",
    "curl": "sidespin that bends the ball to the left, full where more spin would add no more bend at that speed",
    "backswing": "how far the right foot was drawn back behind the ball: nothing at 0.46 m, full at 0.71 m",
    "goal": "scored",
    "accuracy": "scored: `close` for the distance between crossing point and aim point",
    "body_touch": "ball touched by anything but a foot",
    "fall": "fell",
}
if set(MEANING) != set(core.REWARDS):
    sys.exit(f"describe these terms in {Path(__file__).name} first: {sorted(set(MEANING) ^ set(core.REWARDS))}")


def table(names):
    return "| Term | Weight | What it measures |\n|---|---:|---|\n" + "".join(
        f"| `{n}` | {num(core.REWARDS[n])} | {MEANING[n]} |\n" for n in names)


names = list(core.REWARDS)
block = (f"\n**Every step** (weights are per second)\n\n{table(names[:core.NUM_DENSE])}"
         f"\n**Once per kick**\n\n{table(names[core.NUM_DENSE:])}\n")
text = DOC.read_text()
head, rest = text.split(START)
new = head + START + block + rest[rest.index(END):]
if "--check" in sys.argv:
    sys.exit(None if new == text else f"{DOC.name} is out of date, run {Path(__file__).name}")
DOC.write_text(new)
print(f"{len(names)} terms, {'changed' if new != text else 'already up to date'}")
