"""Compares the flight predictor with the simulator on random shots, and checks bounce at several impact speeds."""
import torch

import genesis as gs

gs.init(backend=gs.gpu, precision="32", logging_level="error", performance_mode=True, seed=0)
from g1fk import core
from g1fk.scene import KickScene

n = 1024
k = KickScene(n, randomizable=False)
rq = k.robot.get_qpos().clone()
print("spawn height", rq[0, 2].item(), "get_pos", k.robot.get_pos()[0].tolist())
rq[:, 0] = -30.0
k.robot.set_qpos(rq)
q = torch.zeros(n, 7, device=gs.device)
q[:, 3] = 1.0
q[:, 0] = -torch.rand(n, device=gs.device) * 6 - 2
q[:, 2] = 0.11
v = torch.zeros(n, 6, device=gs.device)
v[:, 0] = torch.rand(n, device=gs.device) * 5 + 3
v[:, 1] = torch.randn(n, device=gs.device) * 0.3
v[: n // 2, 2] = torch.rand(n // 2, device=gs.device) * 3
v[:, 3:] = 15 * torch.randn(n, 3, device=gs.device)
v[:, 5] = 60 * torch.rand(n, device=gs.device) - 20
q[-4, 0], q[-4, 1] = -9.0, -5.0
v[-4] = 0
v[-4, 5] = 40.0  # spinning on the spot, to see how fast sidespin dies
drop = torch.tensor([0.5, 1.0, 2.0], device=gs.device)
q[-3:, 0], q[-3:, 1], q[-3:, 2] = -10.0, 5.0, 0.11 + drop
v[-3:] = 0
k.ball.set_qpos(q)
k.ball.set_dofs_velocity(v)
py, pz, pt, hit = core.predict_crossing(q[:, :3], v[:, :3], v[:, 3:])
prev = q[:, :3].clone()
sy, sz, st = torch.zeros(n, device=gs.device), torch.zeros(n, device=gs.device), torch.full((n,), 99.0, device=gs.device)
z = []
for i in range(200):
    k.step()
    p = k.ball.get_pos().clone()
    f = (-prev[:, 0] / (p[:, 0] - prev[:, 0]).clamp_min(1e-6))
    c = (prev[:, 0] < 0) & (p[:, 0] >= 0) & (st > 90)
    sy = torch.where(c, prev[:, 1] + f * (p[:, 1] - prev[:, 1]), sy)
    sz = torch.where(c, prev[:, 2] + f * (p[:, 2] - prev[:, 2]), sz)
    st = torch.where(c, (i + f) * 0.02, st)
    z.append(p[-3:, 2] - 0.11)
    if i in (0, 24, 49, 99):
        print(f"sidespin on the ground after {(i + 1) * 0.02:.2f} s: {k.ball.get_ang()[-4, 2].item():.1f} rad/s")
    prev = p
z = torch.stack(z)
for j, h in enumerate(drop.tolist()):
    low = next(i for i in range(1, 199) if z[i + 1, j] > z[i, j])
    print(f"drop {h} m: restitution {(z[low:, j].max().item() / h) ** 0.5:.2f}")
both = hit & (st < 90)
print("reached line: predictor", hit.sum().item(), "simulator", (st < 90).sum().item(), "agree", (hit == (st < 90)).float().mean().item())
for name, sel in (("lofted", torch.arange(n, device=gs.device) < n // 2), ("ground", torch.arange(n, device=gs.device) >= n // 2)):
    m = both & sel
    print(name, "mean |dy|", (py - sy)[m].abs().mean().item(), "|dz|", (pz - sz)[m].abs().mean().item(), "|dt|", (pt - st)[m].abs().mean().item())
fast = v[:, :3].norm(dim=-1) > 5
for name, sel in (("shots over 5 m/s", fast), ("under 5 m/s", ~fast), ("sidespin over 30", v[:, 5] > 30), ("under 5", v[:, 5].abs() < 5)):
    m = both & sel
    print(name, "mean |dy|", round((py - sy)[m].abs().mean().item(), 3), "signed", round((py - sy)[m].mean().item(), 3), "dt", round((pt - st)[m].mean().item(), 3))
