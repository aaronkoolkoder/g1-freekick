"""Ball-only drop test: which contact damping ratio gives a football's bounce?"""
import math

import torch

import genesis as gs

gs.init(backend=gs.cpu, precision="32", logging_level="error")
for tc in (0.01, 0.02):
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.02, substeps=4), show_viewer=False,
                     rigid_options=gs.options.RigidOptions(enable_torsional_friction=True, enable_rolling_friction=True))
    m = gs.materials.Rigid(friction=0.6, friction_rolling=0.006)
    ground = scene.add_entity(gs.morphs.Plane(), material=m)
    ball = scene.add_entity(gs.morphs.Sphere(radius=0.11, pos=(0, 0, 1.11)), material=m)
    scene.build(n_envs=2)
    for zeta in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
        for e in (ground, ball):
            for g in e.geoms:
                p = g.get_sol_params().clone()
                p[..., 0], p[..., 1] = tc, zeta
                g.set_sol_params(p)
        q = torch.tensor([[0, 0, 1.11, 1, 0, 0, 0], [0, 0, 0.11, 1, 0, 0, 0]], dtype=torch.float32)
        ball.set_qpos(q)
        v = torch.zeros(2, 6)
        v[1, 0] = 5.0
        ball.set_dofs_velocity(v)
        zs, xs = [], []
        for _ in range(100):
            scene.step()
            zs.append(ball.get_pos()[0, 2].item()); xs.append(ball.get_vel()[1, 0].item())
        low = next(i for i in range(1, 99) if zs[i + 1] > zs[i])
        h = max(zs[low:]) - 0.11
        print(f"tc {tc} zeta {zeta}: rebound {h:.3f} m, restitution {math.sqrt(max(h, 0)):.2f}; "
              f"roll v@0.3s {xs[14]:.2f} @1s {xs[49]:.2f} @2s {xs[99]:.2f}")
