"""Field, goal, ball and robot, shared by training, benchmarks, evaluation and rendering."""
from pathlib import Path

import numpy as np
import torch

import genesis as gs

ROOT = Path(__file__).resolve().parent.parent

BALL_RADIUS = 0.11
BALL_MASS = 0.43
BALL_FRICTION = 0.6  # with the grass and the boot; a pair of geoms gets the larger of its two values
GROUND_FRICTION = 1.0  # under the feet
ROLLING_FRICTION = 0.0187  # m, rolls 7.3 m in FIFA's ramp test (4-8 m allowed)
# Time constant and damping ratio of the ball against ground, boot and posts: a 2 m drop rebounds 0.76 m on average and a
# contact lasts about 10 ms, close to the 9 ms in high-speed footage of kicks. Needs at least 8 physics substeps: with 4 the ball
# gains energy, with 8 single bounces scatter between 0.63 and 1.0 m with the moment of impact, with 16 between 0.69 and 0.86 m.
BALL_CONTACT = (0.023, 0.16)
FULL_TORQUE_UNTIL = 0.5  # share of a motor's top speed up to which it gives full torque; from there it falls to zero at top speed
SPIN_FRICTION = 0.006  # m, 2/3 of friction times an assumed 1.5 cm contact radius: sidespin fades by about 7 rad/s each second on the ground
MAGNUS_MAX = 0.35  # cap on the lift coefficient; below it the coefficient equals the spin ratio r w / v
BALL_AIR = 0.5 * 1.2 * np.pi * BALL_RADIUS**2  # 0.5 rho A, so drag = BALL_AIR Cd v^2
GOAL_WIDTH = 7.32  # inside of the posts, a full-size goal
GOAL_HEIGHT = 2.44  # underside of the crossbar
POST_RADIUS = 0.06
GOAL_DEPTH = 2.0

GROUND, BALL_SIDE, BODY = 1, 2, 8  # collision bits, see scripts/build_robot.py

CONTROL_DT = 0.02


def drag_coefficient(speed):
    """Football drag: about 0.45 for slow shots, falling to 0.2 through the drag crisis near 12 m/s."""
    return 0.2 + 0.25 / (1.0 + torch.exp(speed - 12.0))

# name: (default angle, kp, kd, torque limit, speed limit), limits from Unitree's rev 1.0 URDF where lower
_LEG = {
    "hip_pitch": (-0.20, 100.0, 2.5, 88.0, 32.0),
    "hip_roll": (0.0, 100.0, 2.5, 88.0, 20.0),
    "hip_yaw": (0.0, 100.0, 2.5, 88.0, 32.0),
    "knee": (0.42, 150.0, 4.0, 139.0, 20.0),
    "ankle_pitch": (-0.23, 40.0, 2.0, 35.0, 30.0),
    "ankle_roll": (0.0, 40.0, 2.0, 35.0, 30.0),
}
_ARM = {
    "shoulder_pitch": (0.2, 40.0, 1.5, 25.0, 37.0),
    "shoulder_roll": (0.2, 40.0, 1.5, 25.0, 37.0),
    "shoulder_yaw": (0.0, 40.0, 1.5, 25.0, 37.0),
    "elbow": (0.6, 40.0, 1.5, 25.0, 37.0),
    "wrist_roll": (0.0, 20.0, 1.0, 25.0, 37.0),
}
# Inertia of the spinning rotor seen at the joint, kg m^2, by motor type.
ROTOR = {"knee": 0.0251, "hip_roll": 0.0251, "hip_pitch": 0.0102, "hip_yaw": 0.0102, "waist_yaw": 0.0102,
         "ankle_pitch": 0.0072, "ankle_roll": 0.0072}
ROTOR_ARM = 0.0036
JOINTS = {}
for _side, _sign in (("left", 1.0), ("right", -1.0)):
    for _n, (_q, *_r) in _LEG.items():
        JOINTS[f"{_side}_{_n}_joint"] = (_q, *_r)
JOINTS["waist_yaw_joint"] = (0.0, 100.0, 2.5, 88.0, 32.0)
for _side, _sign in (("left", 1.0), ("right", -1.0)):
    for _n, (_q, *_r) in _ARM.items():
        JOINTS[f"{_side}_{_n}_joint"] = (_q * (_sign if _n == "shoulder_roll" else 1.0), *_r)
JOINT_NAMES = list(JOINTS)
STAND_HEIGHT = 0.785


class KickScene:
    """The goal line is the plane x = 0, the goal is centred on y = 0 and shots travel towards +x."""

    def __init__(self, n_envs, substeps=8, rolling_friction=True, randomizable=True, solver_iterations=10,
                 cameras=None, visuals=False, rendered_envs=(0,), split_substeps=False, net=False, rigid=None, wall=0, keeper=None, env_spacing=(0.0, 0.0)):
        self.n_envs = n_envs
        # The motor limits are updated before every scene step: after every second physics substep, or after each one with
        # split_substeps, which also lets the state be recorded that often.
        self.inner = substeps if split_substeps else max(1, substeps // 2)
        self.goal_q = None
        self.on_substep = None
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=CONTROL_DT / self.inner, substeps=substeps // self.inner),
            rigid_options=gs.options.RigidOptions(
                enable_self_collision=True,
                enable_torsional_friction=rolling_friction,
                enable_rolling_friction=rolling_friction,
                batch_links_info=randomizable,
                batch_dofs_info=False,
                **{**dict(max_collision_pairs=30, iterations=solver_iterations, tolerance=1e-5), **(rigid or {})},
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(rendered_envs), ambient_light=(0.4, 0.4, 0.4),
                                              background_color=(0.09, 0.09, 0.095),
                                              lights=[dict(type="directional", dir=(0.25, -0.35, -1.0),
                                                           color=(1.0, 1.0, 1.0), intensity=5.0)]),
            show_viewer=False,
        )
        add = self.scene.add_entity
        if visuals:
            from . import looks
        self.ground = add(
            # Feet find no ground beyond plane_size, although Genesis documents it as the drawn size only.
            gs.morphs.Plane(contype=GROUND, conaffinity=GROUND, plane_size=(80.0, 80.0), tile_size=(2.0, 2.0)),
            material=gs.materials.Rigid(friction=GROUND_FRICTION),
            surface=looks.floor_surface() if visuals else None,
        )
        # The ball has its own copy of the ground, so it can bounce without making the feet springy.
        self.ball_ground = add(
            gs.morphs.Plane(contype=BALL_SIDE, conaffinity=BALL_SIDE, visualization=False),
            material=gs.materials.Rigid(friction=BALL_FRICTION, friction_rolling=ROLLING_FRICTION),
        )
        if visuals:
            self.ball_skin, self.target_ring = looks.add_props(self.scene)
        white = gs.surfaces.Rough(color=(0.95, 0.95, 0.95))
        post = gs.materials.Rigid(friction=0.4, friction_rolling=1e-4)
        half = GOAL_WIDTH / 2 + POST_RADIUS
        frame = dict(fixed=True, contype=BALL_SIDE, conaffinity=BALL_SIDE)
        self.net = []
        self.goal = [
            add(gs.morphs.Cylinder(pos=(0, y, GOAL_HEIGHT / 2), radius=POST_RADIUS, height=GOAL_HEIGHT, **frame),
                material=post, surface=white)
            for y in (-half, half)
        ]
        self.goal.append(add(
            gs.morphs.Cylinder(pos=(0, 0, GOAL_HEIGHT + POST_RADIUS), euler=(90, 0, 0), radius=POST_RADIUS,
                               height=2 * half + 2 * POST_RADIUS, **frame),
            material=post, surface=white))
        if net:  # soft walls that catch the ball behind the line, for recordings
            t, d, h = 0.1, GOAL_DEPTH, GOAL_HEIGHT + 2 * POST_RADIUS
            w = 2 * half
            for size, pos in (((t, w, h), (d + t / 2, 0, h / 2)), ((d, t, h), (d / 2, half + t / 2, h / 2)),
                              ((d, t, h), (d / 2, -half - t / 2, h / 2)), ((d, w, t), (d / 2, 0, h + t / 2))):
                self.net.append(add(gs.morphs.Box(size=size, pos=pos, visualization=False, **frame), material=post))
        self.ball = add(
            gs.morphs.MJCF(file=str(ROOT / "assets/ball/ball.xml"), pos=(-3, 0, BALL_RADIUS), visualization=not visuals),
            material=gs.materials.Rigid(friction=BALL_FRICTION, friction_rolling=ROLLING_FRICTION),
            surface=gs.surfaces.Rough(color=(0.9, 0.9, 0.9)),
        )
        self.robot = add(gs.morphs.MJCF(file=str(ROOT / "assets/g1/g1_kick.xml"), pos=(-3.4, 0, 0)),
                         material=gs.materials.Rigid(friction=BALL_FRICTION))
        # Optional opponents, see blockers.py: the number of wall players, the keeper's (reaction delay, top speed).
        self.wall = self.keeper = None
        if wall or keeper:
            from . import blockers
            self.wall = blockers.Wall(self.scene, wall) if wall else None
            self.keeper = blockers.Keeper(self.scene, *keeper) if keeper else None
        self.blockers = [b for b in (self.wall, self.keeper) if b]
        self.cameras = {k: self.scene.add_camera(**v) for k, v in (cameras or {}).items()}
        # Genesis would apply the collision bits of a loaded model only between its own parts, so the feet would also stand on
        # the ball's springy ground and the ball would also hit the hard one.
        self.ball._is_local_collision_mask = self.robot._is_local_collision_mask = False
        self.scene.build(n_envs=n_envs, env_spacing=env_spacing)
        for b in self.blockers:
            b.build(self)

        # Genesis averages the settings of the two sides. The boot's capsules only ever meet the ball and the other leg; the feet
        # stand on separate points, so they stay firm.
        boot = [g for g in self.robot.get_link("right_ankle_roll_link").geoms if g.contype != GROUND]
        assert len(boot) == 3
        for geoms in (self.ball.geoms, self.ball_ground.geoms, *(g.geoms for g in self.goal), boot):
            for geom in geoms:
                p = geom.get_sol_params().clone()
                p[..., 0], p[..., 1] = BALL_CONTACT
                geom.set_sol_params(p)

        for body in (e for b in self.blockers for e in b.bodies):
            for geom in body.geoms:
                p = geom.get_sol_params().clone()
                p[..., 0], p[..., 1] = blockers.CONTACT
                geom.set_sol_params(p)

        for entity in self.net:
            for geom in entity.geoms:
                p = geom.get_sol_params().clone()
                p[..., 0], p[..., 1] = 0.03, 4.0
                geom.set_sol_params(p)

        r = self.robot
        dev = gs.device
        self.motor_idx = [r.get_joint(n).dofs_idx_local[0] for n in JOINT_NAMES]
        table = torch.tensor([JOINTS[n] for n in JOINT_NAMES], device=dev, dtype=gs.tc_float)
        self.default_q, self.kp, self.kd, self.torque_limit, self.speed_limit = table.T.contiguous()
        rotor = [ROTOR.get(n.removesuffix("_joint").split("_", 1)[1] if n[:4] in ("left", "righ") else n.removesuffix("_joint"), ROTOR_ARM)
                 for n in JOINT_NAMES]
        r.set_dofs_armature(torch.tensor(rotor, device=dev, dtype=gs.tc_float), self.motor_idx)
        r.set_dofs_kp(self.kp, self.motor_idx)
        r.set_dofs_kv(self.kd, self.motor_idx)
        r.set_dofs_force_range(-self.torque_limit, self.torque_limit, self.motor_idx)

    def drive(self, goal_q):
        """Joint targets for the next control step."""
        self.goal_q = goal_q

    def _motors(self):
        """PD torque within what a motor can give at its present speed, sent as the position target that yields it."""
        q, dq = self.robot.get_dofs_position(self.motor_idx), self.robot.get_dofs_velocity(self.motor_idx)
        share, fall = dq / self.speed_limit, 1.0 - FULL_TORQUE_UNTIL
        high = self.torque_limit * ((1.0 - share) / fall).clamp(-1.0, 1.0)  # negative above top speed: the motor brakes
        low = -self.torque_limit * ((1.0 + share) / fall).clamp(-1.0, 1.0)
        torque = torch.maximum(torch.minimum(self.kp * (self.goal_q - q) - self.kd * dq, high), low)
        self.robot.control_dofs_position(q + (torque + self.kd * dq) / self.kp, self.motor_idx)

    def step(self):
        """One control step, with air drag and spin-induced curl on the ball held constant over the substeps."""
        v = self.ball.get_vel()
        speed = v.norm(dim=-1, keepdim=True)
        spin = self.ball.get_ang()
        # Magnus force: 0.5 rho A Cl v^2, perpendicular to both spin and flight.
        cross = torch.cross(spin, v, dim=-1)
        surface = BALL_RADIUS * spin.norm(dim=-1, keepdim=True)
        cl_over_ratio = (MAGNUS_MAX * speed / surface.clamp_min(1e-3)).clamp_max(1.0)
        force = BALL_AIR * (-drag_coefficient(speed) * speed * v + BALL_RADIUS * cl_over_ratio * cross)
        # Turf brakes sidespin. The solver's torsional friction hardly acts on a rolling ball, so it is added here.
        down = (self.ball.get_pos()[:, 2:] < BALL_RADIUS + 0.01) & (v[:, 2:].abs() < 0.3)
        torque = torch.zeros_like(force)
        torque[:, 2:] = -SPIN_FRICTION * BALL_MASS * 9.81 * down * spin[:, 2:].clamp(-1.0, 1.0)
        for _ in range(self.inner):
            for b in self.blockers:
                b.before_substep()
            if self.goal_q is not None:
                self._motors()
            self.scene.sim.rigid_solver.apply_links_external_wrench(force[:, None], torque[:, None], links_idx=[self.ball.base_link_idx])
            self.scene.step()
            if self.on_substep:
                self.on_substep()
