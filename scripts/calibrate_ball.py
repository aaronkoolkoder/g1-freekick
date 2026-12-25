"""Ball-only drop and roll tests: which contact settings behave like a size 5 football on turf?

Targets, from FIFA's football turf tests: a 2 m drop rebounds 0.60-0.85 m (restitution 0.55-0.65), and a ball leaving a
1 m ramp rolls 4-8 m.
"""
import math
import os

import torch

os.environ.pop("QD_PERFDISPATCH_FORCE", None)  # the forced solver exists on the GPU only
import genesis as gs

gs.init(backend=gs.cpu, precision="32", logging_level="error")
R, M = 0.11, 0.43
heights = torch.linspace(0.2, 2.0, 19)
n = len(heights) + 1
for tc in (0.04, 0.05, 0.06, 0.08):
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.02, substeps=4), show_viewer=False,
                     rigid_options=gs.options.RigidOptions(enable_torsional_friction=True, enable_rolling_friction=True))
    m = gs.materials.Rigid(friction=0.6, friction_rolling=0.0187)
    ground = scene.add_entity(gs.morphs.Plane(), material=m)
    ball = scene.add_entity(gs.morphs.MJCF(file="assets/ball/ball.xml", pos=(0, 0, 1.11)), material=m)
    scene.build(n_envs=n)
    print("mass", ball.get_mass(), "inertia / m r^2", ball.base_link.desc.inertia.diagonal() / (M * R * R))
    for zeta in (0.12, 0.15, 0.18, 0.21, 0.25):
        for e in (ground, ball):
            for g in e.geoms:
                p = g.get_sol_params().clone()
                p[..., 0], p[..., 1] = tc, zeta
                g.set_sol_params(p)
        q = torch.zeros(n, 7)
        q[:, 3] = 1.0
        q[:-1, 2], q[-1, 2] = heights + R, R
        ball.set_qpos(q)
        v = torch.zeros(n, 6)
        v0 = math.sqrt(2 * 9.81 * 1.0 / (5 / 3))  # hollow ball after rolling down 1 m
        v[-1, 0], v[-1, 4] = v0, v0 / R
        ball.set_dofs_velocity(v)
        zs = []
        for _ in range(400):
            scene.step()
            zs.append(ball.get_pos()[:-1, 2].clone())
        zs = torch.stack(zs) - R
        es = []
        for j, h in enumerate(heights.tolist()):
            low = next(i for i in range(1, 399) if zs[i + 1, j] > zs[i, j])
            es.append(math.sqrt(max(zs[low:, j].max().item(), 0) / h))
        es = torch.tensor(es)
        print(f"tc {tc} zeta {zeta}: restitution mean {es.mean():.2f} min {es.min():.2f} max {es.max():.2f}, 2 m drop "
              f"rebounds {2 * es[-1] ** 2:.2f} m; ramp roll {ball.get_pos()[-1, 0]:.1f} m", flush=True)
