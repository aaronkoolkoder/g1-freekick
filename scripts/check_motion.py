"""How natural does a recorded kick look? Shake, foot sliding and body lean, from renders/*.npz (CPU only)."""
import sys

import mujoco
import numpy as np

k = np.load(sys.argv[1])
m = mujoco.MjModel.from_xml_path("assets/g1/g1_kick.xml")
d = mujoco.MjData(m)
feet = [m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
torso = m.body("torso_link").id
dt, rng = float(k["dt"]), np.random.default_rng(0)
# Genesis orders joints breadth first, MuJoCo depth first.
order = [str(n) for n in k["joints"]] if "joints" in k else None
names = [m.joint(i).name for i in range(1, m.njnt)]
col = [7 + order.index(n) for n in names] if order else list(range(7, 7 + len(names)))
out = []
for e in rng.permutation(len(k["goal"]))[:40]:
    q = k["robot"][e]
    kick = int(k["kick_step"][e]) * 4
    if kick > 600:
        continue
    pos, lean = [], []
    for s in range(0, len(q)):
        d.qpos[:7], d.qpos[7:7 + len(names)] = q[s, :7], q[s, col]
        mujoco.mj_kinematics(m, d)
        pos.append(d.xpos[feet].copy())
        lean.append(np.degrees(np.arccos(np.clip(d.xmat[torso].reshape(3, 3)[2, 2], -1, 1))))
    pos = np.array(pos)
    step = np.linalg.norm(np.diff(pos[:, :, :2], axis=0), axis=-1)
    down = pos[1:, :, 2] < pos[:, :, 2].min() + 0.02
    slide = (step * down).sum(0)
    dq = np.diff(q[:, 7:], axis=0) / dt
    after = dq[kick + 160:kick + 400]
    # shake: joint speed left after removing a 0.1 s moving average
    smooth = np.apply_along_axis(lambda v: np.convolve(v, np.ones(20) / 20, "same"), 0, after)
    out.append((slide[0], slide[1], np.abs(after - smooth).mean(), np.abs(after).mean(), max(lean), lean[min(kick + 400, len(lean) - 1)],
                pos[:, 1, 2].max(), kick * dt, (~down[:kick]).any(0)[0]))
o = np.array(out, float)
for n, c in zip(("plant foot slide m", "kicking foot slide m", "shake after kick rad/s", "joint speed after kick rad/s", "max torso lean deg",
                 "torso lean 2 s after deg", "kicking foot height m", "time to kick s", "plant foot lifted before kick"), o.T):
    print(f"{n:32s} mean {c.mean():.3f}  worst {c.max():.3f}")
