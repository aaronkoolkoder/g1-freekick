"""Raw simulator throughput for one batch size (one process each, so memory readings are clean)."""
import argparse
import json
import os
import subprocess
import time

import torch

import genesis as gs
from g1fk.scene import KickScene

p = argparse.ArgumentParser()
p.add_argument("--num-envs", type=int, required=True)
p.add_argument("--substeps", type=int, default=4)
p.add_argument("--no-rolling", action="store_true")
p.add_argument("--iterations", type=int, default=10)
p.add_argument("--steps", type=int, default=80)
a = p.parse_args()
gs.init(backend=gs.gpu, precision="32", logging_level="warning", performance_mode=True)
t0 = time.time()
k = KickScene(a.num_envs, substeps=a.substeps, rolling_friction=not a.no_rolling, solver_iterations=a.iterations)
build = time.time() - t0


q0 = k.robot.get_qpos().clone()


def run(n):
    for i in range(n):
        if i % 40 == 0:
            k.robot.set_qpos(q0)  # keep the robots standing, as they mostly are in training
        target = k.default_q + 0.1 * torch.randn(a.num_envs, len(k.default_q), device=gs.device)
        k.robot.control_dofs_position(target, k.motor_idx)
        k.step()
    k.robot.get_pos().sum().item()


t0 = time.time()
run(20)
warm = time.time() - t0
times = []
for _ in range(3):  # repeated, because Genesis may switch solver variants while it runs
    t0 = time.time()
    run(a.steps)
    times.append((time.time() - t0) / a.steps)
dt = sorted(times)[1] * a.steps
free, total = torch.cuda.mem_get_info()
print(json.dumps(dict(num_envs=a.num_envs, substeps=a.substeps, rolling=not a.no_rolling, iterations=a.iterations,
                      cuda_graph=os.environ.get("QD_GRAPH", "1") == "1",
                      env_steps_per_s=round(a.num_envs * a.steps / dt), ms_per_step=round(1000 * dt / a.steps, 1),
                      ms_runs=[round(1000 * t, 1) for t in times],
                      solver=os.environ.get("QD_PERFDISPATCH_FORCE", "auto"),
                      gpu_used_gb=round((total - free) / 2**30, 2), build_s=round(build, 1), warmup_s=round(warm, 1))))
