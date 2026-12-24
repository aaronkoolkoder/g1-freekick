"""Turn Unitree's official G1 23-DoF MJCF into the model used for training.

Visual meshes, masses, inertias, joint limits and torque limits are untouched.
Changes: placeholder bodies removed, collision meshes replaced by primitives,
and collision bit masks set so only useful pairs are ever tested.

    python scripts/build_robot.py ~/ext/unitree_mujoco/unitree_robots/g1
"""
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Two geoms collide when (a.contype & b.conaffinity) or (b.contype & a.conaffinity).
GROUND, BALL_SIDE, LEGS, BODY = 1, 2, 4, 8  # robot->ground, ball->world, left->right leg, robot->ball

src = Path(sys.argv[1]).expanduser()
dst = Path(__file__).resolve().parent.parent / "assets" / "g1"
(dst / "meshes").mkdir(parents=True, exist_ok=True)

tree = ET.parse(src / "g1_23dof.xml")
root = tree.getroot()
root.set("model", "g1_kick")
world = root.find("worldbody")

dropped = set()
for body in list(world):
    if body.tag == "body" and body.get("name") != "pelvis":
        dropped |= {j.get("name") for j in body.iter("joint")}
        world.remove(body)
for section in ("actuator", "sensor"):
    node = root.find(section)
    if node is not None:
        root.remove(node)  # PD control and torque limits are applied through Genesis

parents = {c: p for p in root.iter() for c in p}
for geom in list(root.iter("geom")):
    if geom.get("contype") == "0":
        continue
    body = parents[geom]
    if body.get("name", "").endswith("ankle_roll_link") and geom.get("type") is None:
        geom.set("contype", str(GROUND))  # Unitree's four sole contact points
        geom.set("conaffinity", "0")
    else:
        body.remove(geom)


def capsule(body, a, b, radius, contype, conaffinity=0):
    ET.SubElement(body, "geom", type="capsule", size=f"{radius}", fromto=" ".join(map(str, (*a, *b))),
                  contype=str(contype), conaffinity=str(conaffinity), density="0", group="3")


bodies = {b.get("name"): b for b in root.iter("body")}
for side in ("left", "right"):
    leg = (BODY | LEGS, 0) if side == "left" else (BODY, LEGS)
    foot = bodies[f"{side}_ankle_roll_link"]
    for y in (-0.022, 0.022):  # sole edges and toe; sized from the foot mesh bounds
        capsule(foot, (-0.045, y, -0.018), (0.124, y, -0.018), 0.016, *leg)
    capsule(foot, (-0.03, 0, 0.004), (0.065, 0, 0.0), 0.019, BODY)  # instep
    capsule(bodies[f"{side}_knee_link"], (0.01, 0, 0.0), (0.0, 0, -0.27), 0.036, leg[0] | GROUND, leg[1])
    capsule(bodies[f"{side}_hip_yaw_link"], (-0.02, 0, -0.03), (-0.07, 0, -0.17), 0.045, BODY)
    capsule(bodies[f"{side}_wrist_roll_rubber_hand"], (0.03, 0, 0.0), (0.2, 0, 0.0), 0.03, BODY | GROUND)
capsule(bodies["torso_link"], (0.0, 0, 0.06), (0.0, 0, 0.44), 0.085, BODY | GROUND)

used = {g.get("mesh") for g in root.iter("geom") if g.get("mesh")}
for mesh in list(root.find("asset")):
    if mesh.tag != "mesh" or mesh.get("name") not in used:
        root.find("asset").remove(mesh)
    else:
        shutil.copy(src / "meshes" / mesh.get("file"), dst / "meshes" / mesh.get("file"))
shutil.copy(src.parent.parent / "LICENSE", dst / "LICENSE")
ET.indent(tree)
tree.write(dst / "g1_kick.xml")
print("dropped joints:", sorted(dropped))
print("kept joints:", len(list(root.iter("joint"))) - 4 - 1)
