"""The graph version of the PPO update has to do the same thing as rsl_rl's. Run as a script for timings."""
import copy
import json
import sys
import time

import pytest
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from g1fk.fast_ppo import GraphPPO
from g1fk.policy import train_cfg

D, STEPS = "cuda", 24


def make(cls, n, seed=0):
    torch.manual_seed(seed)
    cfg = train_cfg("t")
    obs = TensorDict({"policy": torch.randn(n, 90, device=D), "critic": torch.randn(n, 107, device=D)}, batch_size=[n])
    groups = {"actor": ["policy"], "critic": ["critic"]}
    net = lambda k, out: MLPModel(obs, groups, k, out, **{a: copy.deepcopy(b) for a, b in cfg[k].items() if a != "class_name"}).to(D)
    alg_cfg = {k: v for k, v in cfg["algorithm"].items() if k != "class_name"}
    return cls(net("actor", 23), net("critic", 1), RolloutStorage("rl", n, STEPS, obs, [23], D), device=D, **alg_cfg)


def fill(alg, n, seed, size=1.0):
    """A rollout with made-up observations and rewards, collected with the algorithm's own act()."""
    g = torch.Generator(D).manual_seed(seed)
    r = lambda *s: torch.randn(*s, device=D, generator=g)
    with torch.inference_mode():
        for t in range(STEPS):
            obs = TensorDict({"policy": r(n, 90), "critic": r(n, 107)}, batch_size=[n])
            torch.manual_seed(1000 * seed + t)
            act = alg.act(obs)
            alg.process_env_step(obs, size * (3 * obs["critic"][:, 0] + act[:, 0]), r(n) > 2, {})
        alg.compute_returns(obs)


def weights(alg):
    return torch.cat([p.detach().flatten() for m in (alg.actor, alg.critic) for p in m.parameters()])


@pytest.mark.parametrize("fp16,tol", [(False, 0.02), (True, 0.10)])
def test_matches_rsl_rl(fp16, tol):
    n = 512
    ref, fast = make(PPO, n), make(GraphPPO, n)
    fast.fp16 = fp16
    for a, b in ((ref.actor, fast.actor), (ref.critic, fast.critic)):
        b.load_state_dict(a.state_dict())
    start = weights(ref).clone()
    for k in range(3):
        for alg in (ref, fast):
            fill(alg, n, k + 1)
            torch.manual_seed(k)
            loss, stats = alg.update()
        moved, gap = (weights(ref) - start).norm(), (weights(ref) - weights(fast)).norm()
        print(f"fp16 {fp16} update {k}: moved {moved:.4f} gap {gap:.5f} lr {ref.learning_rate:.2e} {fast.learning_rate:.2e}")
        assert gap < tol * moved
        assert abs(ref.learning_rate - fast.learning_rate) < 1e-6


@pytest.mark.parametrize("size", [1.0, 30.0])
def test_fp16_gradient_close_to_fp32(size):
    """Same weights, same minibatch: half precision may only change the gradient by rounding, large rewards included."""
    grads = []
    for fp16 in (False, True):
        alg = make(GraphPPO, 1024)
        alg.fp16, alg.num_learning_epochs, alg.num_mini_batches = fp16, 1, 1
        fill(alg, 1024, 1, size)
        torch.manual_seed(0)
        stats = alg.update()[1]
        assert stats["Optimizer/skipped_actor"] == stats["Optimizer/skipped_critic"] == 0, stats
        grads.append(torch.cat([p.grad.flatten() for p in alg.optimizer.param_groups[0]["params"]]))
    gap = (grads[0] - grads[1]).norm() / grads[0].norm()
    print(f"fp16 gradient, relative gap {gap:.2e}")
    assert gap < 0.01


def test_checkpoints_are_interchangeable():
    fast, ref = make(GraphPPO, 256), make(PPO, 256, seed=1)
    fill(fast, 256, 1)
    fast.update()
    everything = dict(actor=True, critic=True, optimizer=True, iteration=True)
    ref.load(fast.save(), everything, True)
    fill(ref, 256, 2)
    ref.update()
    fast.load(ref.save(), everything, True)
    fill(fast, 256, 3)
    fast.update()
    assert weights(fast).isfinite().all()


if __name__ == "__main__":
    n, rows = 4096, {}
    for name, cls, fp16 in (("rsl_rl", PPO, None), ("graph fp32", GraphPPO, False), ("graph fp16", GraphPPO, True)):
        alg = make(cls, n)
        alg.fp16 = fp16
        times = []
        for k in range(8):
            fill(alg, n, k)
            torch.cuda.synchronize()
            t = time.perf_counter()
            stats = alg.update()[1]
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - t))
        rows[name] = round(sorted(times[2:])[3], 1)
        print(f"{name:12s} {sorted(times[2:])[3]:.1f} ms per update", stats)
    if len(sys.argv) > 1:
        json.dump(dict(robots=n, steps=STEPS, epochs=5, minibatches=4, ms_per_update=rows), open(sys.argv[1], "w"), indent=1)
