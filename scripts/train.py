"""PPO training with a time cap, early stopping, resume and a JSON-lines log.

    python scripts/train.py --name run1 --num-envs 4096 --hours 6
    python scripts/train.py --name run2 --resume logs/run1/model_1000.pt --randomize
"""
import argparse
import json
import time
from pathlib import Path

import torch

import genesis as gs

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--num-envs", type=int, default=4096)
p.add_argument("--hours", type=float, default=6.0)
p.add_argument("--iterations", type=int, default=100000)
p.add_argument("--steps", type=int, default=24, help="environment steps per robot and iteration")
p.add_argument("--substeps", type=int, default=8)
p.add_argument("--resume")
p.add_argument("--level", type=float, help="override the curriculum level")
p.add_argument("--loft", type=float, help="override the top-corner height curriculum")
p.add_argument("--reset-std", type=float, help="reset the exploration noise after resuming")
p.add_argument("--randomize", action="store_true")
p.add_argument("--obs-noise", type=float, default=0.0)
p.add_argument("--kernels", action="store_true", help="use the CUDA kernels in place of the PyTorch maths")
p.add_argument("--entropy", type=float, default=0.004)
p.add_argument("--set", nargs="*", default=[], help="reward overrides, e.g. goal=20 fall=-10")
p.add_argument("--env", nargs="*", default=[], help="other settings of the environment, e.g. power=1 low_driven=10, see DEFAULTS in g1fk/env.py")
p.add_argument("--style", help="reference kick to move like, see scripts/make_reference.py")
p.add_argument("--runup", action="store_true", help="walk up to the ball; --style must be a reference made with --runup")
p.add_argument("--full-share", type=float, default=0.35, help="share of episodes with the whole run-up")
p.add_argument("--style-weight", type=float, default=1.0, help="multiplies the rewards for moving like the reference")
p.add_argument("--task-weight", type=float, default=1.0, help="multiplies the one-off rewards for the shot")
p.add_argument("--swing-weight", type=float, default=0.0, help="reward for the kicking foot following the recorded swing")
p.add_argument("--technique", type=float, default=0.0, help="weight of chest over the ball and standing foot beside it at contact")
p.add_argument("--max-swing-gap", type=float, default=0.0, help="end the episode when that foot is this far (m) from it")
p.add_argument("--must-hit", type=float, default=0.0, help="end the episode when the swing did not send the ball off this fast, m/s")
p.add_argument("--settle", type=float, default=2.0, help="keep balancing this long (s) after the kick before the episode may end")
p.add_argument("--leg-free", type=float, default=0.8)
p.add_argument("--latest-start", type=float, default=0.36, help="run-up: random starts are at least this long (s) before contact")
p.add_argument("--fixed-level", action="store_true", help="switch the curriculum off")
p.add_argument("--max-drift", type=float, default=0.0, help="m from the recorded path at which an episode ends, 0: never")
p.add_argument("--flow", type=float, default=0.0, help="weight of the rewards for one continuous kick")
p.add_argument("--far-bias", type=float, default=1.0, help="below 1: more long shots")
p.add_argument("--inswing", type=float, default=0.5, help="share of kicks aimed at the right post")
p.add_argument("--patience-min", type=float, default=60.0, help="stop after this many minutes without progress")
p.add_argument("--learner", choices=("graph", "rsl_rl"), default="graph", help="CUDA Graph PPO update or rsl_rl's own")
p.add_argument("--seed", type=int, default=1)
a = p.parse_args()

gs.init(backend=gs.gpu, precision="32", logging_level="warning", performance_mode=True, seed=a.seed)
from rsl_rl.runners import OnPolicyRunner

from g1fk import core
from g1fk.env import FreeKickEnv
from g1fk.policy import train_cfg

kernels = None
if a.kernels:
    from g1fk import kernels
weights = dict(core.REWARDS)
for k in ("shot_speed", "shot_aim", "inside", "curl", "backswing", "goal", "accuracy"):
    weights[k] *= a.task_weight
for item in a.set:
    k, v = item.split("=")
    assert k in weights, k
    weights[k] = float(v)
from g1fk.env import DEFAULTS

more = dict(item.split("=") for item in a.env)
assert all(isinstance(DEFAULTS.get(k), float) for k in more), more
env = FreeKickEnv(a.num_envs, dict(randomize=a.randomize, obs_noise=a.obs_noise, reward_weights=weights, style=a.style, flow=a.flow, runup=a.runup, full_share=a.full_share,
                                              style_weight=a.style_weight, max_drift=a.max_drift, swing_weight=a.swing_weight,
                                              max_swing_gap=a.max_swing_gap, must_hit=a.must_hit, technique=a.technique, settle_s=a.settle, leg_free=a.leg_free, latest_start=a.latest_start,
                                              **(dict(level_step=0.0) if a.fixed_level else {}),
                                              far_bias=a.far_bias, inswing_share=a.inswing, **{k: float(v) for k, v in more.items()}),
                  dict(substeps=a.substeps, randomizable=a.randomize), kernels)
log_dir = Path("logs") / a.name
log_dir.mkdir(parents=True, exist_ok=True)
cfg = train_cfg(a.name, a.steps, a.entropy)
if a.learner == "graph":
    cfg["algorithm"]["class_name"] = "g1fk.fast_ppo:GraphPPO"
(log_dir / "config.json").write_text(json.dumps(dict(args=vars(a), env=env.cfg, train=cfg), indent=1, default=str))
runner = OnPolicyRunner(env, cfg, str(log_dir), device=str(gs.device))
base = dict(attempts=0, env_steps=0, train_s=0.0)
if a.resume:
    infos = runner.load(a.resume) or {}
    base.update({k: infos.get(k, 0) for k in base})
    env.level, env.loft = infos.get("level", 0.0), infos.get("loft", 0.0)
if a.level is not None:
    env.level = a.level
if a.loft is not None:
    env.loft = a.loft
if a.resume:
    env.full_rate = infos.get("full_rate", 0.0)
    env.success_rate, env.top_rate = infos.get("success", 0.0), infos.get("top_rate", 0.0)
    env.reset()  # the first episodes were drawn before the curriculum was restored
if a.reset_std:
    with torch.no_grad():
        for n, prm in runner.alg.get_policy().named_parameters():
            if "std" in n:
                prm.fill_(a.reset_std)

start = time.time()
best = dict(score=-1.0, at=start)
jsonl = open(log_dir / "progress.jsonl", "a", buffering=1)


class Stop(Exception):
    pass


def infos():
    return dict(level=env.level, loft=env.loft, attempts=base["attempts"] + env.attempts, success=env.success_rate, top_rate=env.top_rate, full_rate=env.full_rate,
                env_steps=base["env_steps"] + (env.steps_done * a.num_envs), train_s=base["train_s"] + time.time() - start)


def callback(run, it, loss, stats):
    now = time.time()
    # Progress is curriculum levels plus goal rates, so moving to harder shots never counts as getting worse.
    score = env.level + env.loft + env.success_rate + env.top_rate + env.full_rate
    if score > best["score"] + 0.02:
        best.update(score=score, at=now)
        run.save(str(log_dir / "best.pt"), infos())
    if it % 10 == 0:
        log = {k: round(float(v), 4) for k, v in env.last_log.items()}
        jsonl.write(json.dumps(dict(it=it, minutes=round((now - start) / 60, 2), **{
            k: (round(v, 4) if isinstance(v, float) else v) for k, v in infos().items()}, **log)) + "\n")
    if it % 100 == 0:
        run.save(str(log_dir / "latest.pt"), infos())
    if now - start > a.hours * 3600:
        raise Stop(f"time cap of {a.hours} h")
    if now - best["at"] > a.patience_min * 60:
        raise Stop(f"no progress for {a.patience_min:.0f} min")


runner.iteration_callbacks.append(callback)
reason = "iteration limit"
try:
    runner.learn(a.iterations)
except Stop as e:
    reason = str(e)
except KeyboardInterrupt:
    reason = "interrupted"
runner.save(str(log_dir / "final.pt"), infos())
summary = dict(name=a.name, stopped=reason, run_minutes=round((time.time() - start) / 60, 1),
               run_attempts=env.attempts, run_env_steps=env.steps_done * a.num_envs, **infos())
(log_dir / "summary.json").write_text(json.dumps(summary, indent=1))
print("DONE", json.dumps(summary))
