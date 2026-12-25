"""One PPO update on a real rollout, done by rsl_rl and by GraphPPO in FP32 and FP16 from the same state."""
import copy
import sys

import torch

import genesis as gs

gs.init(backend=gs.gpu, precision="32", logging_level="error", performance_mode=True, seed=1)
from rsl_rl.algorithms import PPO
from rsl_rl.runners import OnPolicyRunner

from g1fk import kernels
from g1fk.env import FreeKickEnv
from g1fk.fast_ppo import GraphPPO
from g1fk.policy import train_cfg

env = FreeKickEnv(512, dict(randomize=True, obs_noise=0.02), dict(randomizable=True), kernels)
runner = OnPolicyRunner(env, train_cfg("check"), None, device=str(gs.device))
infos = runner.load(sys.argv[1])
env.level, env.loft = infos["level"], infos.get("loft", 0.0)
alg, rolls = runner.alg, []


def grab():
    if len(rolls) < 3:
        rolls.append(copy.deepcopy(alg.storage))
    return original()


original, alg.update = alg.update, grab
state = copy.deepcopy(alg.save())
runner.learn(8)
alg.actor.distribution._distribution = alg.critic.distribution = None  # cached outputs cannot be copied
all_on = dict(actor=True, critic=True, optimizer=True, iteration=True)
flat = lambda m: torch.cat([p.detach().flatten() for p in m.parameters()])
done = {}
for name, cls, fp16 in (("rsl_rl", PPO, None), ("nudged", PPO, None), ("fp32", GraphPPO, False), ("fp16", GraphPPO, True)):
    cfg = {k: v for k, v in train_cfg("x")["algorithm"].items() if k != "class_name"}
    a = cls(copy.deepcopy(alg.actor), copy.deepcopy(alg.critic), rolls[0], device=alg.device, **cfg)
    a.fp16 = fp16
    a.load(copy.deepcopy(state), all_on, True)
    if name == "nudged":  # control: how far does rsl_rl drift from itself after a rounding-sized change?
        with torch.no_grad():
            for prm in (*a.actor.parameters(), *a.critic.parameters()):
                prm.mul_(1 + 1e-7 * torch.randn_like(prm))
    before = flat(a.actor), flat(a.critic)
    for k in range(3):
        a.storage = copy.deepcopy(rolls[k])
        a.storage.step = rolls[k].step
        torch.manual_seed(k)
        loss, stats = a.update()
        print(name, k, {x: round(float(y), 4) for x, y in loss.items()}, {x.split("/")[1]: f"{y:.3g}" for x, y in stats.items()})
    done[name] = flat(a.actor) - before[0], flat(a.critic) - before[1]
for name in ("nudged", "fp32", "fp16"):
    for j, net in enumerate(("actor", "critic")):
        r, x = done["rsl_rl"][j], done[name][j]
        print(f"{name} {net}: weight change differs by {((r - x).norm() / r.norm()).item():.4f}, cosine {torch.cosine_similarity(r, x, 0).item():.5f}")
