"""Draws every chart in docs/img and prints the matching markdown tables, only from measured data files.

    python scripts/make_charts.py                              # everything there is data for
    python scripts/make_charts.py --runs topcorner loft        # learning curves of a run and its continuation

Anything whose data file is missing is skipped and named. No GPU needed.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Wedge

ROOT = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser()
p.add_argument("--eval", type=Path, default=ROOT / "docs/data/eval.json")
p.add_argument("--bench", type=Path, default=ROOT / "docs/data/kernel_bench.json")
p.add_argument("--profile", type=Path, default=ROOT / "docs/data/loop_profile.jsonl")
p.add_argument("--learner", type=Path, default=ROOT / "docs/data/ppo_bench.json")
p.add_argument("--runs", nargs="*", default=["topcorner", "loft"], help="runs in logs/, each continuing the one before")
p.add_argument("--robots", type=int, default=4096, help="batch size shown in the kernel and profile charts")
p.add_argument("--out", type=Path, default=ROOT / "docs/img")
a = p.parse_args()

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW, REST = "#257de0", "#f47230", "#00b894", "#f2a600", "#c4c4c4"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({
    "font.size": 10, "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
})


def save(fig, name):
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / name, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"\nwrote {a.out / name}")


def heading(ax, title, note=""):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=24 if note else 10)
    if note:
        ax.annotate(note, (0, 1), (0, 8), xycoords="axes fraction", textcoords="offset points", fontsize=9, color=MUTED)


def table(title, head, rows):
    print(f"\n### {title}\n\n| " + " | ".join(head) + " |\n|" + "---|" + "---:|" * (len(head) - 1))
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---- evaluation ----------------------------------------------------------------------------------------------------
def evaluation(path):
    res = json.loads(path.read_text())
    cells = {(c["distance"], c["angle"]): c for c in res["cells"]}
    dists, angles = (sorted({key[i] for key in cells}) for i in (0, 1))
    per_cell = min(c["attempts"] for c in cells.values())
    dr, da = np.diff(dists).min(), np.diff(angles).min()

    # Seen from above with the goal at the top. A positive angle is left of the goal as the kicker sees it.
    fig, ax = plt.subplots(figsize=(9.6, 6.6))
    for (d, ang), c in cells.items():
        v, mid = c["goal"], np.radians(270 - ang)
        ax.add_patch(Wedge((0, 0), d + dr / 2, 270 - ang - da / 2, 270 - ang + da / 2, width=dr, facecolor=BLUES(v),
                           edgecolor=SURFACE, linewidth=2))
        ax.text(d * np.cos(mid), d * np.sin(mid), f"{100 * v:.0f}", ha="center", va="center",
                fontsize=9.5 if d * np.radians(da) > 0.9 else 7.5, color="white" if v > 0.45 else INK)
    r = max(dists) + dr / 2
    ax.plot([-1.3, 1.3], [0, 0], color=INK, linewidth=5, solid_capstyle="butt")
    ax.text(0, 0.25, "goal, 2.6 m wide", ha="center", va="bottom", fontsize=9, color=MUTED)
    for ang in angles:
        t = np.radians(270 - ang)
        side = "" if ang == 0 else " left" if ang > 0 else " right"
        ax.text((r + 0.35) * np.cos(t), (r + 0.35) * np.sin(t), f"{abs(ang):g}°{side}", va="center",
                ha="center" if ang == 0 else "right" if ang > 0 else "left", fontsize=9, color=MUTED)
    edge = np.radians(270 - max(angles) - da / 2)
    for d in dists:
        ax.text(d * np.cos(edge) - 0.12, d * np.sin(edge) + 0.12, f"{d:g} m", ha="right", va="bottom", fontsize=9, color=MUTED)
    ax.set_xlim(-r - 1.2, r + 1.2)
    ax.set_ylim(-r - 0.8, 0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=BLUES, norm=plt.Normalize(0, 100)), ax=ax, shrink=0.5, aspect=22, pad=0.02)
    bar.outline.set_visible(False)
    bar.set_label("goals, %")
    how = "random physics" if res["randomize"] else "nominal physics"
    heading(ax, "Goals scored from each position, %", f"{res['attempts']:,} kicks, at least {per_cell} per position, {how}")
    save(fig, "goal_heatmap.png")

    print(f"\n{res['attempts']:,} kicks with {res['policy']} ({how}): {100 * res['goal']:.1f}% goals, "
          f"{100 * res['fall']:.1f}% falls, {100 * res['clean_goal']:.1f}% goals without a fall")
    names = ["Distance"] + [f"{x:g}°" for x in angles]
    grid = lambda f: [[f"{d:g} m"] + [f(cells[d, x]) if (d, x) in cells else "-" for x in angles] for d in dists]
    metre = lambda v: "-" if v is None else f"{100 * v:.0f}"
    table("Goals, % (positive angles are left of the goal as the kicker sees it)", names, grid(lambda c: f"{100 * c['goal']:.0f}"))
    table("Falls, %", names, grid(lambda c: f"{100 * c['fall']:.1f}"))
    table("Top ball speed, m/s (mean)", names, grid(lambda c: f"{c['ball_speed']:.1f}"))
    table("Distance from the aim point when it scored, cm (mean)", names, grid(lambda c: metre(c["target_error"])))
    rows = []
    for d in dists:
        cs = [c for (x, _), c in cells.items() if x == d]
        n = sum(c["attempts"] for c in cs)
        mean = lambda key: sum(c[key] * c["attempts"] for c in cs) / n
        scored = [(c["target_error"], c["goal"] * c["attempts"]) for c in cs if c["target_error"] is not None]
        err = sum(e * w for e, w in scored) / sum(w for _, w in scored) if scored else None
        rows.append([f"{d:g} m", f"{n:,}", f"{100 * mean('goal'):.1f}%", metre(err) + " cm", f"{mean('ball_speed'):.1f} m/s",
                     f"{100 * mean('fall'):.1f}%"])
    table("By distance, all angles", ["Distance", "Kicks", "Goals", "Distance from aim point", "Top ball speed", "Falls"], rows)


# ---- learning curves -----------------------------------------------------------------------------------------------
def learning(runs):
    rows, starts, stats = [], [], []
    for name in runs:
        # Only iterations with finished kicks carry statistics. train_s and attempts continue across a resumed run.
        part = [r for r in read_jsonl(ROOT / "logs" / name / "progress.jsonl") if "kick/goal_rate" in r]
        starts.append((part[0]["train_s"] / 60, name))
        rows += part
        done = ROOT / "logs" / name / "summary.json"
        if done.exists():
            s = json.loads(done.read_text())
            stats.append([name, f"{s['run_minutes']:.1f} min", f"{s['run_attempts']:,}", f"{s['run_env_steps'] / 1e6:.1f} M"])
    x = np.array([r["train_s"] for r in rows]) / 60
    if (np.diff(x) < 0).any():
        raise SystemExit(f"{runs} do not continue each other: training time jumps back")
    col = lambda key, k=1.0: k * np.array([r.get(key, np.nan) for r in rows], dtype=float)
    panels = [
        ("Goals, %, running average", [("", col("success", 100), BLUE)], (0, 100)),
        ("Difficulty, % of the full range", [("distance and angle", col("level", 100), BLUE),
                                             ("height of top-corner targets", col("loft", 100), ORANGE)], (0, 105)),
        ("Top ball speed, m/s", [("", col("kick/ball_speed"), BLUE)], (0, None)),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(8.6, 7.2), sharex=True, gridspec_kw=dict(hspace=0.42))
    for ax, (title, lines, lim) in zip(axes, panels):
        for label, y, color in lines:
            ax.plot(x, y, color=color, linewidth=2, label=label, solid_joinstyle="round")
        ax.set_ylim(*lim)
        ax.set_xlim(0, x[-1] * 1.01)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", fontsize=10, color=INK, pad=8)
        if len(lines) > 1:
            ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, fontsize=9, borderaxespad=0)
        for t, name in starts[1:]:
            ax.axvline(t, color=MUTED, linewidth=1)
            if ax is axes[0]:
                ax.annotate(f"continues as “{name}”", (t, 0), (5, 6), textcoords="offset points", fontsize=9, color=MUTED)
    axes[-1].set_xlabel(f"training time, minutes ({rows[-1]['attempts']:,} kicks in total)")
    save(fig, "learning_curves.png")
    table("Training runs", ["Run", "Time", "Kicks", "Environment steps"], stats)


# ---- kernels -------------------------------------------------------------------------------------------------------
LABELS = {"pytorch": "PyTorch", "torch_compile": "torch.compile", "cuda_graph": "PyTorch in a CUDA Graph",
          "pytorch_fp16": "PyTorch FP16", "cuda": "own kernel", "cuda_fp32": "own kernel, FP32",
          "cuda_fp16_wmma": "own kernel, FP16 tensor cores"}
times = lambda v: f"{v:,.0f}×" if v >= 10 else f"{v:.1f}×"


def kernels(path):
    bench = json.loads(path.read_text())
    rows = []
    for r in bench:
        for k, ms in r["ms"].items():
            if k != "pytorch":
                rows.append((r["kernel"], r["robots"], k, r["speedup"][k]))
    shown = [r for r in rows if r[1] == a.robots]
    shown.sort(key=lambda r: (r[0] == "policy", -r[3]))

    fig, ax = plt.subplots(figsize=(8.6, 0.44 * len(shown) + 1.0))
    y = np.arange(len(shown))[::-1]
    for own, color, label in ((True, BLUE, "own CUDA kernel"), (False, ORANGE, "same network, other PyTorch modes")):
        at = [i for i, r in enumerate(shown) if r[2].startswith("cuda") and r[2] != "cuda_graph"] if own else \
             [i for i, r in enumerate(shown) if not r[2].startswith("cuda") or r[2] == "cuda_graph"]
        ax.scatter([shown[i][3] for i in at], y[at], s=70, color=color, edgecolor=SURFACE, linewidth=1.5, label=label, zorder=3)
    for r, yy in zip(shown, y):
        ax.annotate(times(r[3]), (r[3], yy), (9, 0), textcoords="offset points", va="center", fontsize=9.5)
    ax.axvline(1, color=MUTED, linewidth=1.5, dashes=(6, 4), zorder=1)
    ax.annotate("PyTorch, 1×", (1, 1), (0, 4), xycoords=("data", "axes fraction"), textcoords="offset points", ha="center",
                fontsize=9, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 4000)
    ticks = (0.3, 1, 10, 100, 1000)
    ax.set_xticks(ticks, [f"{v:g}×" if v < 1000 else "1,000×" for v in ticks])
    ax.minorticks_off()
    ax.set_yticks(y, [r[0] if r[2] == "cuda" else f"policy: {LABELS[r[2]]}" for r in shown], color=INK)
    ax.set_ylim(-0.7, len(shown) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("speed compared with the plain PyTorch version (log scale)")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title(f"Kernel speed at {a.robots:,} robots", loc="left", fontsize=12, fontweight="bold", pad=24)
    save(fig, "kernel_speedup.png")

    sizes = sorted({r["robots"] for r in bench})
    ms = lambda v: f"{v:.0f}" if v >= 100 else f"{v:.2f}" if v >= 1 else f"{v:.3f}"
    three = [r for r in bench if r["kernel"] != "policy"]
    table("Kernels against PyTorch, milliseconds per call (median)", ["Kernel", "Robots", "PyTorch", "Own kernel", "Speedup"],
          [[r["kernel"], f"{r['robots']:,}", ms(r["ms"]["pytorch"]), ms(r["ms"]["cuda"]), times(r["speedup"]["cuda"])]
           for r in sorted(three, key=lambda r: (r["kernel"], r["robots"]))])
    policy = {r["robots"]: r["ms"] for r in bench if r["kernel"] == "policy"}
    table("Policy network, milliseconds per call (median)", ["Version"] + [f"{n:,} robots" for n in sizes],
          [[LABELS[k]] + [ms(policy[n][k]) for n in sizes] for k in policy[sizes[0]]])


# ---- the whole training loop ---------------------------------------------------------------------------------------
GROUPS = [("physics (Genesis)", ("physics",), BLUE), ("shot prediction", ("shot prediction",), ORANGE),
          ("PPO update", ("PPO update",), AQUA), ("reward and observation maths", ("reward maths", "observation maths"), YELLOW)]


def learner(path):
    ms = json.loads(path.read_text())["ms_per_update"]
    names = {"rsl_rl": "rsl_rl", "graph fp32": "CUDA Graph, FP32", "graph fp16": "CUDA Graph, FP16"}
    table("PPO update on made-up data, milliseconds (median)", ["Version", "Time", "Speedup"],
          [[names[k], f"{v:.1f}", f"{ms['rsl_rl'] / v:.1f}×"] for k, v in ms.items()])


def profile(path):
    versions = {}  # the latest measurement of each version
    for r in read_jsonl(path):
        learner = r.get("learner", "rsl_rl")
        if r["robots"] != a.robots or (r["rigid"] and learner == "rsl_rl"):
            continue  # another batch size, or an experiment with physics settings only
        skipped = r.get("skipped_fp16_last_update") or 0
        skipped = sum(skipped) if isinstance(skipped, list) else skipped  # newer rows: one count per network
        if skipped:
            print(f"\nleft out the {learner} learner at {r['steps_per_s']:,} steps/s: "
                  f"{skipped:.0f} FP16 minibatches overflowed and were skipped, so it was not learning")
            continue
        name = {"torch": "Plain PyTorch", "cuda": "CUDA kernels"}[r["ops"]]
        name += {"rsl_rl": "", "graph": " + FP16 graph learner", "graph_fp32": " + FP32 graph learner"}[learner]
        if r["rigid"]:
            name += " (" + ", ".join(f"solver {k} {v}" for k, v in r["rigid"].items()) + ")"
        versions[name] = r
    names = sorted(versions, key=lambda n: -versions[n]["ms_per_iteration"])

    fig, ax = plt.subplots(figsize=(8.6, 0.55 * len(names) + 1.1))
    longest = max(r["ms_per_iteration"] for r in versions.values())
    for y, name in zip(range(len(names))[::-1], names):
        r, left = versions[name], 0.0
        parts = [(g, sum(r["stages_ms"].get(k, 0.0) for k in keys), color) for g, keys, color in GROUPS]
        parts.append(("everything else", r["ms_per_iteration"] - sum(v for _, v, _ in parts), REST))
        for g, v, color in parts:
            ax.barh(y, v, left=left, height=0.42, color=color, edgecolor=SURFACE, linewidth=1.5, label=g if y == 0 else None)
            if v > 0.07 * longest:
                ax.text(left + v / 2, y, f"{v:,.0f}", ha="center", va="center", fontsize=9, color="white" if color == BLUE else INK)
            left += v
        ax.annotate(f"{r['steps_per_s']:,} steps/s", (left, y), (7, 0), textcoords="offset points", va="center", fontsize=9.5)
    ax.set_yticks(range(len(names))[::-1], [n.replace(" + ", "\n+ ").replace(" (", "\n(") for n in names], color=INK)
    ax.set_xlim(0, longest * 1.2)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(f"milliseconds per training iteration ({a.robots:,} robots, 24 steps each)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, fontsize=9, borderaxespad=0.2, handlelength=1, handleheight=1)
    ax.set_title("Where the training time goes", loc="left", fontsize=12, fontweight="bold", pad=48)
    save(fig, "loop_profile.png")

    stages = sorted({k for r in versions.values() for k in r["stages_ms"]},
                    key=lambda k: (k == "other", -max(r["stages_ms"].get(k, 0) for r in versions.values())))
    cell = lambda r, k: f"{r['stages_ms'][k]:,.1f} ({100 * r['stages_ms'][k] / r['ms_per_iteration']:.1f}%)" if k in r["stages_ms"] else "-"
    rows = [[k] + [cell(versions[n], k) for n in names] for k in stages]
    rows.append(["**total**"] + [f"**{versions[n]['ms_per_iteration']:,.1f}**" for n in names])
    rows.append(["**steps per second**"] + [f"**{versions[n]['steps_per_s']:,}**" for n in names])
    table("Milliseconds per training iteration", ["Stage"] + names, rows)

    if "Plain PyTorch" in versions and "CUDA kernels" in versions:
        old, new = versions["Plain PyTorch"], versions["CUDA kernels"]
        total, now = old["ms_per_iteration"], new["ms_per_iteration"]
        rows = []
        for label, keys in (("shot prediction", ("shot prediction",)), ("reward and observation", ("reward maths", "observation maths")),
                            ("all three", ("shot prediction", "reward maths", "observation maths"))):
            t0, t1 = (sum(r["stages_ms"][k] for k in keys) for r in (old, new))
            f, s = t0 / total, t0 / t1
            rows.append([label, f"{100 * f:.1f}%", times(s), f"{1 / (1 - f + f / s):.2f}×", f"{1 / (1 - f):.2f}×"])
        table("Amdahl's law from the plain PyTorch profile",
              ["Stages replaced", "Share of the loop", "Speedup of that share", "Predicted loop speedup", "Limit"], rows)
        maths = ("shot prediction", "reward maths", "observation maths")
        rest = [r["ms_per_iteration"] - sum(r["stages_ms"][k] for k in maths) for r in (old, new)]
        print(f"\nMeasured loop speedup {total / now:.2f}×. Stages no kernel touches: {rest[0]:,.0f} ms before, {rest[1]:,.0f} ms after.")


for data, draw in ((a.eval, evaluation), (a.bench, kernels), (a.profile, profile), (a.learner, learner)):
    draw(data) if data.exists() else print(f"\nskipped, no data yet: {data}")
missing = [r for r in a.runs if not (ROOT / "logs" / r / "progress.jsonl").exists()]
if a.runs:
    print(f"\nskipped learning curves, no logs for {missing}") if missing else learning(a.runs)
