"""Checks the scene by eye and by number: does the robot stand, does the ball roll and bounce sensibly?"""
import sys

import torch
from PIL import Image

import genesis as gs

gs.init(backend=gs.gpu, precision="32", logging_level="info", performance_mode=False)
from g1fk import core
from g1fk.scene import KickScene

cams = dict(side=dict(res=(960, 540), pos=(-3.2, -2.6, 1.1), lookat=(-3.0, 0, 0.5), fov=45),
            back=dict(res=(960, 540), pos=(-6.0, 0.8, 1.6), lookat=(-1.0, 0, 0.6), fov=45))
k = KickScene(4, cameras=cams, visuals=True)
print("mass", k.robot.get_mass(), "ball", k.ball.get_mass(), "n_dofs", k.robot.n_dofs, "geoms", k.robot.n_geoms)
f0 = [k.cameras[c].render()[0] for c in cams]
for i in range(150):
    k.robot.control_dofs_position(k.default_q.expand(4, -1), k.motor_idx)
    k.scene.step()
    if i % 25 == 0:
        fz = k.robot.get_link("right_ankle_roll_link").get_pos()[0, 2].item()
        print(i, "pelvis", [round(v, 3) for v in k.robot.get_pos()[0].tolist()], "ankle z", round(fz, 3))
f1 = [k.cameras[c].render()[0] for c in cams]
out = Image.new("RGB", (1920, 1080))
for i, f in enumerate(f0 + f1):
    out.paste(Image.fromarray(f), (960 * (i % 2), 540 * (i // 2)))
out.save("renders/smoke.png")

# Ball checks: rolling at 5 m/s, a 1 m drop, a lofted shot; compared with the flight predictor.
q = torch.zeros(4, 7, device=gs.device)
q[:, 3] = 1
q[:, 0] = -6.0
q[:, 1] = torch.tensor([2.0, 2.5, 3.0, 0.3], device=gs.device)
q[:, 2] = torch.tensor([0.11, 1.0, 0.11, 0.11], device=gs.device)
v = torch.tensor([[5.0, 0, 0], [0, 0, 0], [5.0, 0, 3.0], [6.0, 0, 1.5]], device=gs.device)
k.ball.set_qpos(q)
k.ball.set_dofs_velocity(torch.cat((v, 0 * v), -1))
pred = core.predict_crossing(q[:, :3], v)
prev = q[:, :3].clone()
peak = 0.0
fallen = False
for i in range(150):
    k.scene.step()
    p = k.ball.get_pos().clone()
    if p[1, 2] < 0.13:
        fallen = True
    if fallen:
        peak = max(peak, p[1, 2].item())
    for e in range(4):
        if prev[e, 0] < 0 <= p[e, 0]:
            print("env", e, "crossed t", round((i + 1) * 0.02, 2), "yz", [round(x, 2) for x in p[e, 1:].tolist()])
    if i in (25, 50):
        print("ball0 v", [round(x, 2) for x in k.ball.get_vel()[0].tolist()])
    prev = p
print("rebound height from 1 m drop (centre):", round(peak, 3))
print("predicted t", pred[2].tolist(), "y", pred[0].tolist(), "z", pred[1].tolist(), "hit", pred[3].tolist())
