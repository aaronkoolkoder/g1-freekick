"""Where does a training iteration go? Times every stage of the real PPO loop, starting from a trained policy.

The GPU is drained around each stage, so the times add up, at the cost of a slightly slower loop.
    python scripts/profile_loop.py logs/run/final.pt --ops cuda
"""
import argparse
import json
import time
import types
from collections import defaultdict
from pathlib import Path

import torch

import genesis as gs

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--ops", choices=("cuda", "torch"), default="cuda")
p.add_argument("--learner", choices=("rsl_rl", "graph", "graph_fp32"), default="rsl_rl")
p.add_argument("--num-envs", type=int, default=4096)
p.add_argument("--iterations", type=int, default=12)
p.add_argument("--rigid", default="{}", help="JSON with extra RigidOptions")
p.add_argument("--config", help="config.json of a training run, to time its exact settings instead of the standing kick")
p.add_argument("--out")
a = p.parse_args()
gs.init(backend=gs.gpu, precision="32", logging_level="error", performance_mode=True, seed=1)
from rsl_rl.runners import OnPolicyRunner

from g1fk import core, kernels
from g1fk.env import FreeKickEnv
from g1fk.policy import train_cfg

ops = kernels if a.ops == "cuda" else core
run = json.loads(Path(a.config).read_text())["env"] if a.config else {}
env = FreeKickEnv(a.num_envs, dict(randomize=True, obs_noise=0.02) | run, dict(randomizable=True, rigid=json.loads(a.rigid)), ops)
cfg = train_cfg("profile")
if a.learner != "rsl_rl":
    cfg["algorithm"]["class_name"] = "g1fk.fast_ppo:GraphPPO"
runner = OnPolicyRunner(env, cfg, None, device=str(gs.device))
if a.learner != "rsl_rl":
    runner.alg.fp16 = a.learner == "graph"
infos = runner.load(a.checkpoint)
env.level, env.loft = infos["level"], infos.get("loft", 0.0)

spent, stack = defaultdict(float), []


def timed(name, fn):
    def run(*args, **kw):
        torch.cuda.synchronize()
        now = time.perf_counter()
        if stack:
            spent[stack[-1][0]] += now - stack[-1][1]
        stack.append([name, now])
        out = fn(*args, **kw)
        torch.cuda.synchronize()
        now = time.perf_counter()
        spent[name] += now - stack.pop()[1]
        if stack:
            stack[-1][1] = now
        return out
    return run


runner.learn(4)  # warm-up
env.ops = types.SimpleNamespace(compute_obs=timed("observation maths", ops.compute_obs),
                                compute_rewards=timed("reward maths", ops.compute_rewards),
                                predict_crossing=timed("shot prediction", ops.predict_crossing))
env.k.step = timed("physics", env.k.step)
env._refresh = timed("read state", env._refresh)
env._events = timed("contacts and goals", env._events)
env._reset = timed("resets", env._reset)
env.get_observations = timed("observation glue", env.get_observations)
env.step = timed("env glue", env.step)
runner.alg.act = timed("policy and critic", runner.alg.act)
runner.alg.process_env_step = timed("storage", runner.alg.process_env_step)
runner.alg.compute_returns = timed("returns", runner.alg.compute_returns)
runner.alg.update = timed("PPO update", runner.alg.update)
torch.cuda.synchronize()
t0 = time.perf_counter()
runner.learn(a.iterations)
torch.cuda.synchronize()
wall = (time.perf_counter() - t0) / a.iterations
ms = {k: round(1000 * v / a.iterations, 1) for k, v in sorted(spent.items(), key=lambda x: -x[1])}
ms["other"] = round(1000 * wall - sum(ms.values()), 1)
res = dict(config=a.config and Path(a.config).parent.name, ops=a.ops, learner=a.learner, robots=a.num_envs, rigid=json.loads(a.rigid), ms_per_iteration=round(1000 * wall, 1),
           steps_per_s=round(a.num_envs * 24 / wall), goal_rate=round(env.success_rate, 3), stages_ms=ms)
if hasattr(runner.alg, "_skipped"):
    res["skipped_fp16_last_update"] = runner.alg._skipped.tolist()
    res["loss_scales"] = runner.alg._scales.tolist()
print("RESULT", json.dumps(res))
for k, v in ms.items():
    print(f"  {k:20s} {v:8.1f} ms  {v / wall / 10:5.1f}%")
if a.out:
    with open(Path(a.out), "a") as f:
        f.write(json.dumps(res) + "\n")
