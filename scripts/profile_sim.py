"""Per-kernel GPU time inside one Genesis step."""
import argparse
import time

import torch

import genesis as gs

p = argparse.ArgumentParser()
p.add_argument("--num-envs", type=int, default=4096)
p.add_argument("--stand", action="store_true", help="hold robots up by resetting often, as in training")
a = p.parse_args()
gs.init(backend=gs.gpu, precision="32", logging_level="error", performance_mode=True)
import quadrants as qd
from g1fk.scene import KickScene

k = KickScene(a.num_envs)
q0 = k.robot.get_qpos().clone()


def run(n):
    for i in range(n):
        if a.stand and i % 40 == 0:
            k.robot.set_qpos(q0)
        k.robot.control_dofs_position(k.default_q + 0.1 * torch.randn(a.num_envs, 23, device=gs.device), k.motor_idx)
        k.step()
    k.robot.get_pos().sum().item()


run(20)
t = time.time(); run(80); dt = time.time() - t
print(f"wall ms/step {1000 * dt / 80:.1f}  steps/s {80 * a.num_envs / dt:.0f}")
try:
    qd.profiler.clear_kernel_profiler_info(); run(40); qd.sync(); qd.profiler.print_kernel_profiler_info("count")
except Exception as e:
    print("profiler", e)
