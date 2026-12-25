"""Batched free-kick environment with the interface rsl_rl expects."""
import math

import torch
from tensordict import TensorDict

import genesis as gs

from . import core

try:
    from . import kernels as fast_ops
except ImportError:
    fast_ops = core  # CUDA kernels not built, use the PyTorch versions
from .scene import BALL_MASS, BALL_RADIUS, CONTROL_DT, GOAL_HEIGHT, GOAL_WIDTH, JOINT_NAMES, STAND_HEIGHT, KickScene

DEFAULTS = dict(
    episode_s=4.0,
    settle_s=1.5,  # keep balancing this long after the kick before the episode may end
    action_scale=0.25,
    dist_min=2.0,
    dist_max=8.0,
    angle_max=60.0,  # degrees
    level=0.0,  # curriculum level: 0 = close and centred, 1 = the full range
    level_step=0.02,
    promote_at=0.65,
    demote_at=0.35,
    randomize=False,
    obs_noise=0.0,
    ball_ahead=0.36,  # ball centre in front of the pelvis
    ball_right=0.11,  # and to its right, in line with the right foot
    stand_noise=0.04,
    yaw_noise=0.12,
    joint_noise=0.06,
    target_y=0.8,
    reward_weights=core.REWARDS,
)
SHOT_DELAY = 5  # control steps between first touch and judging the shot


class FreeKickEnv:
    def __init__(self, num_envs, cfg=None, scene_kwargs=None, kernels=None):
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.num_envs = num_envs
        self.num_actions = len(JOINT_NAMES)
        self.device = gs.device
        self.dt = CONTROL_DT
        self.max_episode_length = math.ceil(self.cfg["episode_s"] / self.dt)
        self.kernels = kernels  # module with compute_obs / compute_rewards / predict_crossing, default PyTorch
        self.ops = kernels or core
        self.k = KickScene(num_envs, **(scene_kwargs or {}))
        self.robot, self.ball = self.k.robot, self.k.ball
        self.level = float(self.cfg["level"])
        self.auto_reset = True

        r = self.robot
        self.feet_idx = [r.get_link(f"{s}_ankle_roll_link").idx_local for s in ("left", "right")]
        lo, hi = r.get_dofs_limit(self.k.motor_idx)
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        self.q_lo, self.q_hi = mid - 0.95 * half, mid + 0.95 * half
        self.motor_q_idx = [r.get_joint(n).qs_idx_local[0] for n in JOINT_NAMES]
        self.weights = torch.tensor([self.cfg["reward_weights"][k] for k in core.REWARDS], device=self.device)

        n, d = num_envs, self.device
        z = lambda *s: torch.zeros((n, *s), device=d)
        b = lambda: torch.zeros(n, dtype=torch.bool, device=d)
        self.actions, self.last_actions = z(self.num_actions), z(self.num_actions)
        self.target, self.spot = z(2), z(2)  # aim point (y, z); (distance, angle)
        self.kicked, self.shot_done, self.resolved, self.goal, self.touched_body = b(), b(), b(), b(), b()
        self.kick_step = torch.full((n,), 10**6, device=d)
        self.max_speed, self.cross_err, self.cross_yz = z(), z(), z(2)
        self.prev_ball_vel, self.prev_ball_pos = z(3), z(3)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=d)
        self.episode_sums = z(len(core.REWARDS))
        self.strength = torch.ones(n, 1, device=d)
        self.dr = z(3)
        self.attempts = 0
        self.success_rate = 0.0
        self.extras = {}
        self.last_log = {}
        self.steps_done = 0
        self._foot_offset = torch.tensor([0.04, 0.0, -0.01], device=d)
        self.reset()

    # ---- state -------------------------------------------------------------------------------------------------
    def _refresh(self):
        r = self.robot
        self.base_pos, self.base_quat = r.get_pos(), r.get_quat()
        self.base_vel, self.base_ang = r.get_vel(), r.get_ang()
        self.q = r.get_dofs_position(self.k.motor_idx)
        self.dq = r.get_dofs_velocity(self.k.motor_idx)
        self.foot_pos = r.get_links_pos(self.feet_idx)
        self.foot_vel = r.get_links_vel(self.feet_idx)
        self.ball_pos, self.ball_vel = self.ball.get_pos(), self.ball.get_vel()

    def _rand(self, n, lo, hi):
        return torch.rand(n, device=self.device) * (hi - lo) + lo

    def spot_range(self):
        c = self.cfg
        far = c["dist_min"] + 0.5 + self.level * (c["dist_max"] - c["dist_min"] - 0.5)
        return c["dist_min"], far, math.radians(8 + self.level * (c["angle_max"] - 8))

    def _reset(self, ids, spot=None, target=None):
        n, c = len(ids), self.cfg
        if n == 0:
            return
        if spot is None:
            near, far, ang = self.spot_range()
            spot = torch.stack((self._rand(n, near, far), self._rand(n, -ang, ang)), -1)
        if target is None:
            ty = self._rand(n, -c["target_y"], c["target_y"])
            target = torch.stack((ty, torch.full_like(ty, 0.3)), -1)
        self.spot[ids], self.target[ids] = spot, target
        dist, ang = spot[:, 0], spot[:, 1]
        ball = torch.stack((-dist * ang.cos(), dist * ang.sin(), torch.full_like(dist, BALL_RADIUS)), -1)
        # The robot faces its aim point, with the ball in front of its right foot.
        face = torch.atan2(target[:, 0] - ball[:, 1], -ball[:, 0])
        yaw = face + self._rand(n, -c["yaw_noise"], c["yaw_noise"])
        ahead = c["ball_ahead"] + self._rand(n, -1, 1) * c["stand_noise"]
        right = c["ball_right"] + self._rand(n, -1, 1) * c["stand_noise"]
        x = ball[:, 0] - ahead * face.cos() - right * face.sin()
        y = ball[:, 1] - ahead * face.sin() + right * face.cos()

        qpos = torch.zeros(n, self.robot.n_qs, device=self.device)
        qpos[:, 0], qpos[:, 1], qpos[:, 2] = x, y, STAND_HEIGHT
        qpos[:, 3], qpos[:, 6] = (yaw / 2).cos(), (yaw / 2).sin()
        qpos[:, self.motor_q_idx] = self.k.default_q + c["joint_noise"] * (
            2 * torch.rand(n, self.num_actions, device=self.device) - 1)
        self.robot.set_qpos(qpos, envs_idx=ids, zero_velocity=True)
        ball_q = torch.zeros(n, 7, device=self.device)
        ball_q[:, :3], ball_q[:, 3] = ball, 1.0
        self.ball.set_qpos(ball_q, envs_idx=ids, zero_velocity=True)
        if c["randomize"]:
            self._randomize(ids)

        for t in (self.actions, self.last_actions, self.max_speed, self.cross_err, self.prev_ball_vel,
                  self.episode_sums, self.cross_yz):
            t[ids] = 0.0
        for t in (self.kicked, self.shot_done, self.resolved, self.goal, self.touched_body):
            t[ids] = False
        self.prev_ball_pos[ids] = ball
        self.kick_step[ids] = 10**6
        self.episode_length_buf[ids] = 0

    def _randomize(self, ids):
        n = len(ids)
        mass, friction = self._rand(n, 0.40, 0.46), self._rand(n, 0.7, 1.3)
        self.ball.set_mass(mass, envs_idx=ids)
        self.robot.set_friction_ratio(friction[:, None].expand(n, self.robot.n_links), envs_idx=ids)
        self.strength[ids] = self._rand(n, 0.9, 1.1)[:, None]
        self.dr[ids] = torch.stack((mass / BALL_MASS - 1, friction - 1, self.strength[ids, 0] - 1), -1)

    def reset(self):
        self._reset(torch.arange(self.num_envs, device=self.device))
        self._refresh()
        return self.get_observations()

    # ---- stepping ----------------------------------------------------------------------------------------------
    def step(self, actions):
        self.actions = actions.clamp(-8.0, 8.0)
        # The motor's position error is scaled per robot, which is what a weaker or stronger motor does to PD.
        goal_q = self.k.default_q + self.cfg["action_scale"] * self.actions
        if self.cfg["randomize"]:
            goal_q = self.q + self.strength * (goal_q - self.q)
        self.robot.control_dofs_position(goal_q, self.k.motor_idx)
        self.k.step()
        self.steps_done += 1
        self.episode_length_buf += 1
        self._refresh()
        torque = self.robot.get_dofs_control_force(self.k.motor_idx)

        ev = self._events()
        gravity = torch.zeros_like(self.base_pos)
        gravity[:, 2] = -1.0
        state = dict(
            base_pos=self.base_pos, base_vel=self.base_vel, gravity=core.rotate_inverse(self.base_quat, gravity),
            q=self.q, dq=self.dq, default_q=self.k.default_q, q_lo=self.q_lo, q_hi=self.q_hi, torque=torque,
            action=self.actions, last_action=self.last_actions, foot_pos=self.foot_pos, foot_vel=self.foot_vel,
            ball_pos=self.ball_pos, target=self.target, time=self.episode_length_buf * self.dt, kicked=self.kicked,
            cross_err=self.cross_err, **ev,
        )
        reward, terms = self.ops.compute_rewards(state, self.weights, self.dt)
        self.episode_sums += terms

        timeout = self.episode_length_buf >= self.max_episode_length
        settled = self.episode_length_buf - self.kick_step > self.cfg["settle_s"] / self.dt
        done = ev["fell"] | timeout | (self.resolved & settled) | self.k.scene.get_error_envs_mask()
        self.extras = {"time_outs": (done & ~ev["fell"]).float()}
        self.prev_ball_vel, self.prev_ball_pos = self.ball_vel.clone(), self.ball_pos.clone()
        self.last_actions = self.actions.clone()
        self.fell = ev["fell"]
        if self.auto_reset:
            ids = done.nonzero(as_tuple=True)[0]
            if len(ids):
                self._log(ids)
                self._reset(ids)
                self._refresh()
        return self.get_observations(), reward, done, self.extras

    def _events(self):
        """Contacts, shot quality, goals and falls that happened during this control step."""
        step = self.episode_length_buf
        jump = (self.ball_vel - self.prev_ball_vel).norm(dim=-1) > 0.35
        near_line = self.ball_pos[:, 0] > -0.35
        toe = self.foot_pos + _rotate(self.robot.get_links_quat(self.feet_idx), self._foot_offset)
        foot_gap = (self.ball_pos[:, None] - toe).norm(dim=-1).amin(-1)
        base_gap = (self.ball_pos - self.base_pos)[:, :2].norm(dim=-1)
        touch = jump & ~near_line & (base_gap < 0.9)
        foot_touch = touch & (foot_gap < 0.30)
        body = touch & ~foot_touch & ~self.touched_body
        self.touched_body |= body
        first = touch & ~self.kicked
        self.kicked |= first
        self.kick_step = torch.where(first, step, self.kick_step)
        speed = self.ball_vel.norm(dim=-1)
        self.max_speed = torch.maximum(self.max_speed, speed)

        # Judge the shot once, shortly after contact, by predicting where the ball will cross the line.
        shot = (step - self.kick_step == SHOT_DELAY) & ~self.shot_done
        self.shot_done |= shot
        shot_speed, aim_err = torch.zeros_like(speed), torch.full_like(speed, 10.0)
        ids = shot.nonzero(as_tuple=True)[0]
        if len(ids):
            y, z, _, hit = self.ops.predict_crossing(self.ball_pos[ids], self.ball_vel[ids],
                                                       self.ball.get_ang()[ids])
            to_goal = torch.stack((-self.ball_pos[ids, 0], self.target[ids, 0] - self.ball_pos[ids, 1]), -1)
            to_goal = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-3)
            shot_speed[ids] = (self.ball_vel[ids, :2] * to_goal).sum(-1)
            err = (y - self.target[ids, 0]).abs() + (z - GOAL_HEIGHT + BALL_RADIUS).clamp_min(0.0)
            aim_err[ids] = torch.where(hit, err, 10.0)

        crossed = (self.prev_ball_pos[:, 0] < 0) & (self.ball_pos[:, 0] >= 0) & ~self.resolved
        frac = (-self.prev_ball_pos[:, 0] / (self.ball_pos[:, 0] - self.prev_ball_pos[:, 0]).clamp_min(1e-6))[:, None]
        at = (self.prev_ball_pos + frac * (self.ball_pos - self.prev_ball_pos))[:, 1:]
        inside = (at[:, 0].abs() < GOAL_WIDTH / 2) & (at[:, 1] < GOAL_HEIGHT)
        self.cross_yz = torch.where(crossed[:, None], at, self.cross_yz)
        self.cross_err = torch.where(crossed, (at[:, 0] - self.target[:, 0]).abs(), self.cross_err)
        scored = crossed & inside & ~self.touched_body
        self.goal |= scored
        out = (self.ball_pos[:, 1].abs() > 10.0) | (self.ball_pos[:, 0] < -11.0)
        stopped = self.kicked & (speed < 0.05) & (step - self.kick_step > 10)
        self.resolved |= crossed | out | stopped
        up = 1 - 2 * (self.base_quat[:, 1] ** 2 + self.base_quat[:, 2] ** 2)
        fell = (self.base_pos[:, 2] < 0.45) | (up < 0.5)
        return dict(shot=shot, shot_speed=shot_speed, aim_err=aim_err, scored=scored, body_touch=body, fell=fell)

    def get_observations(self):
        time_left = 1.0 - self.episode_length_buf / self.max_episode_length
        obs = self.ops.compute_obs(self.base_pos, self.base_quat, self.base_ang, self.q, self.dq, self.k.default_q,
                                   self.last_actions, self.ball_pos, self.ball_vel, self.foot_pos, self.target,
                                   time_left, self.kicked)
        priv = torch.cat((obs, core.rotate_inverse(self.base_quat, self.base_vel), self.base_pos[:, 2:],
                          0.2 * self.foot_vel.flatten(1), self.foot_pos[:, :, 2], self.shot_done[:, None].float(),
                          self.dr), -1)
        if self.cfg["obs_noise"] > 0:
            obs = obs + self.cfg["obs_noise"] * torch.randn_like(obs)
        return TensorDict({"policy": obs, "critic": priv}, batch_size=[self.num_envs])

    # ---- statistics and curriculum -----------------------------------------------------------------------------
    def _log(self, ids):
        goal = self.goal[ids].float()
        kicked = self.kicked[ids].float()
        self.attempts += len(ids)
        w = min(1.0, len(ids) / 2000)
        self.success_rate += w * (goal.mean().item() - self.success_rate)
        c = self.cfg
        if self.success_rate > c["promote_at"]:
            self.level = min(1.0, self.level + c["level_step"] * w)
        elif self.success_rate < c["demote_at"]:
            self.level = max(0.0, self.level - c["level_step"] * w)
        log = {f"reward/{k}": v for k, v in zip(core.REWARDS, self.episode_sums[ids].mean(0))}
        ng = goal.sum().clamp_min(1)
        log |= {
            "kick/goal_rate": goal.mean(), "kick/touch_rate": kicked.mean(),
            "kick/fall_rate": self.fell[ids].float().mean(), "kick/ball_speed": self.max_speed[ids].mean(),
            "kick/aim_error_m": (self.cross_err[ids] * goal).sum() / ng,
            "kick/body_touch_rate": self.touched_body[ids].float().mean(),
            "curriculum/level": self.level, "curriculum/attempts": float(self.attempts),
        }
        self.extras["log"] = self.last_log = log


def _rotate(quat, vec):
    w, u = quat[..., :1], quat[..., 1:]
    v = vec.expand_as(u)
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)
