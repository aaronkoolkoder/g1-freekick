"""Field, goal, ball and robot, shared by training, benchmarks, evaluation and rendering."""
from pathlib import Path

import numpy as np
import torch

import genesis as gs

ROOT = Path(__file__).resolve().parent.parent

BALL_RADIUS = 0.11
BALL_MASS = 0.43
BALL_FRICTION = 0.6
ROLLING_FRICTION = 0.006  # m, decelerates a rolling ball at about 0.38 m/s^2
BALL_CONTACT = (0.02, 0.2)  # time constant and damping ratio, restitution 0.5 (scripts/calibrate_ball.py)
BALL_DRAG = 0.5 * 1.2 * 0.25 * np.pi * BALL_RADIUS**2  # 0.5 rho Cd A, F = -k |v| v
GOAL_WIDTH = 2.6  # inside of the posts
GOAL_HEIGHT = 1.8  # underside of the crossbar
POST_RADIUS = 0.04
GOAL_DEPTH = 0.9

GROUND, BALL_SIDE, BODY = 1, 2, 8  # collision bits, see scripts/build_robot.py

CONTROL_DT = 0.02

# name: (default angle, kp, kd, torque limit)
_LEG = {
    "hip_pitch": (-0.20, 100.0, 2.5, 88.0),
    "hip_roll": (0.0, 100.0, 2.5, 88.0),
    "hip_yaw": (0.0, 100.0, 2.5, 88.0),
    "knee": (0.42, 150.0, 4.0, 139.0),
    "ankle_pitch": (-0.23, 40.0, 2.0, 50.0),
    "ankle_roll": (0.0, 40.0, 2.0, 50.0),
}
_ARM = {
    "shoulder_pitch": (0.2, 40.0, 1.5, 25.0),
    "shoulder_roll": (0.2, 40.0, 1.5, 25.0),
    "shoulder_yaw": (0.0, 40.0, 1.5, 25.0),
    "elbow": (0.6, 40.0, 1.5, 25.0),
    "wrist_roll": (0.0, 20.0, 1.0, 25.0),
}
JOINTS = {}
for _side, _sign in (("left", 1.0), ("right", -1.0)):
    for _n, (_q, *_r) in _LEG.items():
        JOINTS[f"{_side}_{_n}_joint"] = (_q, *_r)
JOINTS["waist_yaw_joint"] = (0.0, 100.0, 2.5, 88.0)
for _side, _sign in (("left", 1.0), ("right", -1.0)):
    for _n, (_q, *_r) in _ARM.items():
        JOINTS[f"{_side}_{_n}_joint"] = (_q * (_sign if _n == "shoulder_roll" else 1.0), *_r)
JOINT_NAMES = list(JOINTS)
STAND_HEIGHT = 0.785


class KickScene:
    """The goal line is the plane x = 0, the goal is centred on y = 0 and shots travel towards +x."""

    def __init__(self, n_envs, substeps=4, rolling_friction=True, randomizable=True, solver_iterations=10,
                 cameras=None, visuals=False, rendered_envs=(0,), split_substeps=False, env_spacing=(0.0, 0.0)):
        self.n_envs = n_envs
        # With split_substeps every physics substep is its own scene step, so its state can be recorded.
        self.inner = substeps if split_substeps else 1
        self.on_substep = None
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=CONTROL_DT / self.inner, substeps=substeps // self.inner),
            rigid_options=gs.options.RigidOptions(
                enable_self_collision=True,
                max_collision_pairs=30,
                iterations=solver_iterations,
                tolerance=1e-5,
                enable_torsional_friction=rolling_friction,
                enable_rolling_friction=rolling_friction,
                batch_links_info=randomizable,
                batch_dofs_info=False,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(rendered_envs), ambient_light=(0.35, 0.35, 0.35)),
            show_viewer=False,
        )
        add = self.scene.add_entity
        grass = gs.surfaces.Rough(color=(0.20, 0.42, 0.16))
        self.ground = add(
            gs.morphs.Plane(contype=GROUND, conaffinity=GROUND),
            material=gs.materials.Rigid(friction=0.8),
            surface=grass if visuals else None,
        )
        # The ball has its own copy of the ground, so it can bounce without making the feet springy.
        self.ball_ground = add(
            gs.morphs.Plane(contype=BALL_SIDE, conaffinity=BALL_SIDE, visualization=False),
            material=gs.materials.Rigid(friction=BALL_FRICTION, friction_rolling=ROLLING_FRICTION),
        )
        if visuals:
            from .looks import build_props
            for path, colour in build_props():
                add(gs.morphs.Mesh(file=str(path), fixed=True, collision=False),
                    surface=gs.surfaces.Rough(color=colour))
        white = gs.surfaces.Rough(color=(0.95, 0.95, 0.95))
        post = gs.materials.Rigid(friction=0.4, friction_rolling=1e-4)
        half = GOAL_WIDTH / 2 + POST_RADIUS
        frame = dict(fixed=True, contype=BALL_SIDE, conaffinity=BALL_SIDE)
        self.goal = [
            add(gs.morphs.Cylinder(pos=(0, y, GOAL_HEIGHT / 2), radius=POST_RADIUS, height=GOAL_HEIGHT, **frame),
                material=post, surface=white)
            for y in (-half, half)
        ]
        self.goal.append(add(
            gs.morphs.Cylinder(pos=(0, 0, GOAL_HEIGHT + POST_RADIUS), euler=(90, 0, 0), radius=POST_RADIUS,
                               height=2 * half + 2 * POST_RADIUS, **frame),
            material=post, surface=white))
        self.ball = add(
            gs.morphs.Sphere(radius=BALL_RADIUS, pos=(-3, 0, BALL_RADIUS), contype=BALL_SIDE,
                             conaffinity=BALL_SIDE | BODY),
            material=gs.materials.Rigid(rho=BALL_MASS / (4 / 3 * np.pi * BALL_RADIUS**3), friction=BALL_FRICTION,
                                        friction_rolling=ROLLING_FRICTION),
            surface=gs.surfaces.Rough(color=(1.0, 0.55, 0.10)),
        )
        self.robot = add(gs.morphs.MJCF(file=str(ROOT / "assets/g1/g1_kick.xml"), pos=(-3.4, 0, 0)))
        self.cameras = {k: self.scene.add_camera(**v) for k, v in (cameras or {}).items()}
        self.scene.build(n_envs=n_envs, env_spacing=env_spacing)

        for entity in (self.ball, self.ball_ground, *self.goal):
            for geom in entity.geoms:
                p = geom.get_sol_params().clone()
                p[..., 0], p[..., 1] = BALL_CONTACT
                geom.set_sol_params(p)

        r = self.robot
        dev = gs.device
        self.motor_idx = [r.get_joint(n).dofs_idx_local[0] for n in JOINT_NAMES]
        table = torch.tensor([JOINTS[n] for n in JOINT_NAMES], device=dev, dtype=gs.tc_float)
        self.default_q, self.kp, self.kd, self.torque_limit = table.T.contiguous()
        r.set_dofs_kp(self.kp, self.motor_idx)
        r.set_dofs_kv(self.kd, self.motor_idx)
        r.set_dofs_force_range(-self.torque_limit, self.torque_limit, self.motor_idx)

    def step(self):
        """One control step, with quadratic air drag on the ball held constant over the substeps."""
        v = self.ball.get_vel()
        drag = -BALL_DRAG * v.norm(dim=-1, keepdim=True) * v
        for _ in range(self.inner):
            self.scene.sim.rigid_solver.apply_links_external_wrench(drag[:, None], links_idx=[self.ball.base_link_idx])
            self.scene.step()
            if self.on_substep:
                self.on_substep()
