"""Batched free-kick environment with the interface rsl_rl expects."""
import math

import numpy as np
import torch
from tensordict import TensorDict

import genesis as gs

from . import core, flow, power, style

try:
    from . import kernels as fast_ops
except ImportError:
    fast_ops = core  # CUDA kernels not built, use the PyTorch versions
from .scene import BALL_MASS, BALL_RADIUS, CONTROL_DT, GOAL_HEIGHT, GOAL_WIDTH, JOINT_NAMES, STAND_HEIGHT, KickScene

DEFAULTS = dict(
    episode_s=4.0,
    style=None,  # reference kick (scripts/make_reference.py) to move like, replaces the pose and arms rewards
    runup=False,  # start behind the ball and walk up to it; needs a style reference made with --runup
    full_share=0.35,  # run-up: share of episodes that begin at the start of the run-up, the rest begin at a random point of it
    latest_start=0.36,  # run-up: random starts are at least this many seconds before contact
    style_weight=1.0,  # multiplies the rewards for moving like the reference
    max_drift=0.0,  # m; with a run-up, end the episode when the pelvis strays this far from the recorded path (0: never)
    swing_weight=0.0,  # run-up: multiplies the rewards for the kicking foot following the recorded swing
    max_swing_gap=0.0,  # m; end the episode when that foot is this far from the recorded swing (0: never)
    must_hit=0.0,  # m/s; with a run-up, end the episode when the ball has not been hit at least this fast HIT_BY after contact is due
    technique=0.0,  # run-up: multiplies the reward for chest over the ball and standing foot beside it, see style.py
    power=0.0,  # run-up: multiplies the rewards for a powerful strike, see power.py
    strike_free=0.0,  # run-up: share of the style rewards that does not count around the strike
    low_driven=0.0,  # reward for a shot at a bottom corner that flies flat instead of being lobbed
    leg_free=0.8,  # how much of the kicking leg's style is waived around contact, to leave room for aiming
    flow=0.0,  # weight of the rewards for one continuous kick, see flow.py
    settle_s=2.0,  # keep balancing this long after the kick before the episode may end
    action_scale=0.25,
    dist_min=5.0,
    dist_max=20.0,  # a real free kick from just outside the penalty area; at 11.8 m/s the ball still rolls in from here
    angle_max=45.0,  # degrees
    extra_s=1.2,  # added to the episode for long shots; the clock the policy sees stays at 0
    air_to=16.5,  # m, about as far as a ball at 14.5 m/s can fly in without touching the ground
    long_share=0.2,  # share of kicks from further away than that
    air=10.0,  # reward for a shot that carries to the goal line through the air, fading over 3 m short of it
    air_goal=10.0,  # extra reward for a goal that did not touch the ground on its way
    far_bias=1.0,  # below 1: more long shots, where the ball has time to curl
    inswing_share=0.5,  # share aimed at the right post, where a right foot's inside curl brings the ball in
    level=0.0,  # curriculum level: 0 = close and centred, 1 = the full range
    level_step=0.02,
    promote_at=0.65,
    demote_at=0.35,
    randomize=False,
    obs_noise=0.0,
    ball_ahead=0.42,  # ball centre in front of the pelvis
    ball_right=0.11,  # and to its right, in line with the right foot
    open_stance=0.6,  # rad, body turned to the right of the shot so the inside of the right boot faces it
    stand_noise=0.04,
    yaw_noise=0.12,
    joint_noise=0.06,
    target_y=(2.5, 3.3),  # aim points sit near a post; the inside of the post is at 3.66 m
    target_z=(0.2, 0.7),  # low aim points
    top_z=2.0,  # centre of the ball for the top corners, its upper edge 0.33 m under the bar
    top_share=0.65,  # share of kicks aimed at a top corner
    ground_from=16.5,  # m, from here on shots are asked to arrive along the ground
    top_speed=16.5,  # m/s, a top corner is only asked for where a shot this fast can reach it: everywhere up to 20 m
    top_promote_at=0.30,
    top_demote_at=0.10,
    loft=0.0,  # curriculum for the height of the top aim points
    windup_s=(0.2, 0.6),  # kicks before the first time earn nothing for technique, after the second everything
    randomize_from=0.3,  # curriculum level at which randomised physics, delay and noise switch on
    reward_weights=core.REWARDS,
)
HIT_BY = 0.14  # s
SHOT_DELAY = 5  # control steps between first touch and judging the shot


class FreeKickEnv:
    def __init__(self, num_envs, cfg=None, scene_kwargs=None, kernels=None):
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.num_envs = num_envs
        self.num_actions = len(JOINT_NAMES)
        self.device = gs.device
        self.dt = CONTROL_DT
        self.lead = 0  # control steps of run-up before the moment at which the standing kick would start
        if self.cfg["runup"]:
            self.style = style.Reference(np.load(self.cfg["style"]), self.device)
            assert "path" in self.style.data, "the run-up needs a reference made with --runup"
            self.lead = round((-self.style.t0 - style.CONTACT_AT) / self.dt)
        self.kick_length = math.ceil(self.cfg["episode_s"] / self.dt)
        self.max_episode_length = self.kick_length + self.lead + round(self.cfg["extra_s"] / self.dt)
        self.kernels = kernels  # module with compute_obs / compute_rewards / predict_crossing, default PyTorch
        self.ops = kernels or core
        self.k = KickScene(num_envs, **(scene_kwargs or {}))
        self.robot, self.ball = self.k.robot, self.k.ball
        self.level = float(self.cfg["level"])
        self.loft = float(self.cfg["loft"])
        self.auto_reset = True

        r = self.robot
        self.feet_idx = [r.get_link(f"{s}_ankle_roll_link").idx_local for s in ("left", "right")]
        lo, hi = r.get_dofs_limit(self.k.motor_idx)
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        self.q_lo, self.q_hi = mid - 0.95 * half, mid + 0.95 * half
        self.motor_q_idx = [r.get_joint(n).qs_idx_local[0] for n in JOINT_NAMES]
        self.after_kick = [list(core.REWARDS).index(k) for k in ("stance", "recover")]
        self.flow = flow.Flow(num_envs, self.device) if self.cfg["flow"] else None
        if self.cfg["style"]:
            self.cfg["reward_weights"] = {**self.cfg["reward_weights"], "pose": 0.0, "arms": 0.0}
            if not self.cfg["runup"]:
                self.style = style.Reference(np.load(self.cfg["style"]), self.device)
            self.style_weights = self.cfg["style_weight"] * torch.tensor(list(style.TRACKING.values()), device=self.device)
            self.shot_yaw = torch.zeros(num_envs, device=self.device)
            self.style_sums = torch.zeros(num_envs, len(style.TRACKING), device=self.device)
        if self.cfg["runup"]:
            self.ball_spot = torch.zeros(num_envs, 3, device=self.device)
            self.full = torch.zeros(num_envs, dtype=torch.bool, device=self.device)  # episode has the whole run-up
            self.path_sums = torch.zeros(num_envs, device=self.device)
            self.swing_sums = torch.zeros(num_envs, device=self.device)
            self.form_sums = torch.zeros_like(self.swing_sums)
        self.full_rate = 0.0  # goal rate of kicks with the whole run-up
        self.weights = torch.tensor([self.cfg["reward_weights"][k] for k in core.REWARDS], device=self.device)

        n, d = num_envs, self.device
        z = lambda *s: torch.zeros((n, *s), device=d)
        b = lambda: torch.zeros(n, dtype=torch.bool, device=d)
        self.actions, self.last_actions = z(self.num_actions), z(self.num_actions)
        self.last_dq = z(self.num_actions)
        self.target, self.spot = z(2), z(2)  # aim point (y, z); (distance, angle)
        self.kicked, self.shot_done, self.resolved, self.goal, self.touched_body = b(), b(), b(), b(), b()
        self.kick_step = torch.full((n,), 10**6, device=d)
        self.max_speed, self.cross_err, self.cross_yz = z(), z(), z(2)
        self.high = b()  # aiming at a top corner
        self.bounced = b()  # the ball touched the ground between the kick and the goal line
        self.lean, self.plant = z(), z()  # trunk lean towards the target (rad) and standing foot behind the ball (m) at contact
        self.foot_speed, self.rise, self.carried, self.apex = z(), z(), z(), z()  # at contact in m/s, see power.py; highest point of the shot in m
        self.prev_strike = z(3)
        self.prev_foot_gap = z() + 10.0  # m, ball to the nearer foot one control step ago
        self.short = z()  # m, how far in front of the goal line the shot comes down
        self.back = z()  # how far the right foot was drawn back behind the ball, m
        self.inner_side, self.inside, self.sidespin = z(3), z(), z()  # technique of the last kick
        self.prev_ball_vel, self.prev_ball_pos = z(3), z(3)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=d)
        self.episode_sums = z(len(core.REWARDS))
        self.strength = torch.ones(n, 1, device=d)
        self.delayed = torch.zeros(n, 1, dtype=torch.bool, device=d)  # commands arrive one step (20 ms) late
        self.dr = z(4)
        self.attempts = 0
        self.success_rate = 0.0
        self.top_rate = 0.0  # share of top-corner attempts that score within 0.3 m of the aimed height
        self.extras = {}
        self.last_log = {}
        self.steps_done = 0
        self._y_axis = torch.tensor([0.0, 1.0, 0.0], device=d)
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
            mid = min(far, c["air_to"])
            dist = near + (mid - near) * torch.rand(n, device=self.device) ** c["far_bias"]
            if far > mid:
                long = torch.rand(n, device=self.device) < c["long_share"]
                dist = torch.where(long, self._rand(n, mid, far), dist)
            spot = torch.stack((dist, self._rand(n, -ang, ang)), -1)
        if target is None:
            side = torch.where(torch.rand(n, device=self.device) < c["inswing_share"], -1.0, 1.0)
            z = self._rand(n, *c["target_z"])
            z = torch.where(spot[:, 0] > c["ground_from"], self._rand(n, BALL_RADIUS, 0.3), z)
            # Highest point a ball at top_speed can reach at this distance, without drag.
            v2, x = c["top_speed"] ** 2, spot[:, 0]
            reach = BALL_RADIUS + v2 / (2 * core.GRAVITY) - core.GRAVITY * x * x / (2 * v2)
            low = c["target_z"][1]
            top = low + 0.1 + self.loft * (c["top_z"] - low - 0.1)
            top = torch.minimum(reach, top + self._rand(n, -0.1, 0.0))
            high = (torch.rand(n, device=self.device) < c["top_share"]) & (top >= low)
            target = torch.stack((side * self._rand(n, *c["target_y"]), torch.where(high, top, z)), -1)
            self.high[ids] = high
        self.spot[ids], self.target[ids] = spot, target
        dist, ang = spot[:, 0], spot[:, 1]
        ball = torch.stack((-dist * ang.cos(), dist * ang.sin(), torch.full_like(dist, BALL_RADIUS)), -1)
        # Side-footed stance: the ball lies on the line to the aim point, the body is turned away to its right.
        face = torch.atan2(target[:, 0] - ball[:, 1], -ball[:, 0])
        yaw = face - c["open_stance"] + self._rand(n, -c["yaw_noise"], c["yaw_noise"])
        ahead = c["ball_ahead"] + self._rand(n, -1, 1) * c["stand_noise"]
        right = c["ball_right"] + self._rand(n, -1, 1) * c["stand_noise"]
        x = ball[:, 0] - ahead * face.cos() - right * face.sin()
        y = ball[:, 1] - ahead * face.sin() + right * face.cos()

        qpos = torch.zeros(n, self.robot.n_qs, device=self.device)
        qpos[:, 0], qpos[:, 1], qpos[:, 2] = x, y, STAND_HEIGHT
        qpos[:, 3], qpos[:, 6] = (yaw / 2).cos(), (yaw / 2).sin()
        qpos[:, self.motor_q_idx] = self.k.default_q + c["joint_noise"] * (
            2 * torch.rand(n, self.num_actions, device=self.device) - 1)
        if self.lead:
            started, motion = self._runup_start(ids, ball, face, qpos)
        self.robot.set_qpos(qpos, envs_idx=ids, zero_velocity=True)
        if self.lead:
            self.robot.set_dofs_velocity(motion, envs_idx=ids)
        if self.cfg["style"]:
            self.shot_yaw[ids], self.style_sums[ids] = face, 0.0
        ball_q = torch.zeros(n, 7, device=self.device)
        ball_q[:, :3], ball_q[:, 3] = ball, 1.0
        self.ball.set_qpos(ball_q, envs_idx=ids, zero_velocity=True)
        if c["randomize"] and self.level >= c["randomize_from"]:
            self._randomize(ids)

        for t in (self.actions, self.last_actions, self.last_dq, self.max_speed, self.cross_err, self.prev_ball_vel,
                  self.episode_sums, self.cross_yz, self.inside, self.sidespin, self.back, self.short, self.lean, self.plant,
                  self.foot_speed, self.rise, self.carried, self.apex, self.prev_strike):
            t[ids] = 0.0
        for t in (self.kicked, self.shot_done, self.resolved, self.goal, self.touched_body, self.bounced):
            t[ids] = False
        self.prev_ball_pos[ids] = ball
        self.prev_foot_gap[ids] = 10.0
        self.kick_step[ids] = 10**6
        self.episode_length_buf[ids] = 0
        if self.flow:
            self.flow.reset(ids, ball, target)
        for b in self.k.blockers:
            b.reset(ids, ball, target)
        if self.lead:
            self.episode_length_buf[ids] = started  # the clock is that of the reference
            self.last_dq[ids] = motion[:, self.k.motor_idx]
            # As if the joints had been commanded to where they are, so the first step has no jump.
            self.actions[ids] = self.last_actions[ids] = (
                (qpos[:, self.motor_q_idx] - self.k.default_q) / c["action_scale"]).clamp(-8.0, 8.0)

    def _runup_start(self, ids, ball, face, qpos):
        """Fill qpos with a point of the run-up; returns the step of the reference clock and the joint velocities."""
        n, c = len(ids), self.cfg
        last = self.lead + round((style.CONTACT_AT - c["latest_start"]) / self.dt)
        started = (torch.rand(n, device=self.device) * last).long()
        full = torch.rand(n, device=self.device) < c["full_share"]
        started = torch.where(full, 0, started)
        s = style.start_state(self.style, self.style.t0 + started * self.dt, ball, face)
        noise = lambda k, size: size * (2 * torch.rand(n, k, device=self.device) - 1)
        qpos[:, :3] = s["pos"]
        qpos[:, :2] += noise(2, c["stand_noise"])
        qpos[:, 2] += 0.005  # a little air instead of starting inside the ground
        qpos[:, 3:7] = s["quat"]
        qpos[:, self.motor_q_idx] = s["q"] + noise(self.num_actions, c["joint_noise"])
        v = torch.zeros(n, self.robot.n_dofs, device=self.device)
        v[:, :3], v[:, 3:6], v[:, self.k.motor_idx] = s["vel"], s["ang"], s["dq"]
        self.ball_spot[ids], self.full[ids], self.path_sums[ids] = ball, full, 0.0
        self.swing_sums[ids] = self.form_sums[ids] = 0.0
        return started, v

    def _randomize(self, ids):
        n = len(ids)
        mass, friction = self._rand(n, 0.40, 0.46), self._rand(n, 0.7, 1.3)
        self.ball.set_mass(mass, envs_idx=ids)
        self.k.ground.set_friction_ratio(friction[:, None], envs_idx=ids)  # the boot keeps its grip on the ball
        self.strength[ids] = self._rand(n, 0.9, 1.1)[:, None]
        self.delayed[ids] = torch.rand(n, 1, device=self.device) < 0.5
        self.dr[ids] = torch.stack((mass / BALL_MASS - 1, friction - 1, self.strength[ids, 0] - 1,
                                     self.delayed[ids, 0].float()), -1)

    def reset(self):
        self._reset(torch.arange(self.num_envs, device=self.device))
        self._refresh()
        return self.get_observations()

    # ---- stepping ----------------------------------------------------------------------------------------------
    def step(self, actions):
        self.actions = actions.clamp(-8.0, 8.0)
        # The motor's position error is scaled per robot, which is what a weaker or stronger motor does to PD.
        sent = torch.where(self.delayed, self.last_actions, self.actions)
        goal_q = self.k.default_q + self.cfg["action_scale"] * sent
        if self.cfg["randomize"]:
            goal_q = self.q + self.strength * (goal_q - self.q)
        self.k.drive(goal_q)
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
            ball_pos=self.ball_pos, target=self.target, time=(self.episode_length_buf - self.lead) * self.dt, kicked=self.kicked,
            cross_err=self.cross_err, dq_max=self.k.speed_limit, last_dq=self.last_dq, **ev,
        )
        reward, terms = self.ops.compute_rewards(state, self.weights, self.dt)
        if self.cfg["style"] or self.flow:  # no reward for feet together while the leg follows through
            since = state["time"] - (self.kick_step - self.lead) * self.dt
            early = self.kicked & (since < (style.FOLLOW if self.cfg["style"] else flow.FOLLOW_S))
            dropped = terms[:, self.after_kick] * early[:, None]
            terms[:, self.after_kick] -= dropped
            reward = reward - dropped.sum(-1)
        if self.flow:
            reward = reward + self.cfg["flow"] * self.flow.rewards(
                self.foot_pos[:, 1], self.foot_vel[:, 1], self.kicked, since, ev["shot"] * ev["ready"], ev["shot_speed"]).sum(-1)
        bound = 1.0  # share of the style rewards that counts
        if self.lead and self.cfg["strike_free"]:
            phase = self.style.phase(state["time"], (self.kick_step - self.lead) * self.dt, self.kicked)
            bound = 1.0 - self.cfg["strike_free"] * power.strike_window(phase)
        if self.cfg["style"]:
            extra, parts = style.tracking_rewards(
                dict(state, base_quat=self.base_quat, shot_yaw=self.shot_yaw, kick_time=(self.kick_step - self.lead) * self.dt),
                self.style, self.style_weights, self.dt, self.cfg["leg_free"])
            reward = reward + extra * bound
            self.style_sums += parts
        strayed = torch.zeros_like(ev["fell"])
        if self.lead:
            near_path, drift = style.path_reward(
                dict(state, shot_yaw=self.shot_yaw, kick_time=(self.kick_step - self.lead) * self.dt), self.style, self.ball_spot, self.dt)
            near_path = near_path * self.cfg["style_weight"] * bound
            reward = reward + near_path
            self.path_sums += near_path
            if self.cfg["max_drift"]:
                strayed = drift > self.cfg["max_drift"]
            if self.cfg["must_hit"]:
                due = (state["time"] - style.CONTACT_AT - HIT_BY).abs() < self.dt / 2
                strayed = strayed | (due & (self.max_speed < self.cfg["must_hit"]))
            struck = self.kick_step == self.episode_length_buf
            ahead = torch.stack((self.shot_yaw.cos(), self.shot_yaw.sin()), -1)
            strike = torch.stack(((self.foot_vel[:, 1, :2] * ahead).sum(-1), self.base_vel[:, 2], (self.base_vel[:, :2] * ahead).sum(-1)), -1)
            now = torch.maximum(strike, self.prev_strike) * struck[:, None]  # the ball is hit somewhere within the control step
            self.foot_speed, self.rise, self.carried = self.foot_speed + now[:, 0], self.rise + now[:, 1], self.carried + now[:, 2]
            self.prev_strike = strike
            if self.cfg["power"]:
                reward = reward + self.cfg["power"] * power.strike_reward(*now.T) * ev["ready"] * (ev["inside"] >= 0.0)
            self.lean = torch.where(struck, style.lean(self.base_quat, self.shot_yaw), self.lean)
            self.plant = torch.where(struck, style.plant_behind(self.foot_pos, self.ball_spot, self.shot_yaw), self.plant)
            if self.cfg["technique"]:
                form = self.cfg["technique"] * style.technique_reward(
                    dict(state, base_quat=self.base_quat, shot_yaw=self.shot_yaw, kick_time=(self.kick_step - self.lead) * self.dt),
                    self.style, self.ball_spot, self.high, self.dt)
                reward = reward + form
                self.form_sums += form
            if self.cfg["swing_weight"]:
                swing, gap = style.swing_reward(
                    dict(state, shot_yaw=self.shot_yaw, kick_time=(self.kick_step - self.lead) * self.dt), self.style, self.ball_spot, self.dt)
                swing = swing * self.cfg["swing_weight"] * bound
                reward = reward + swing
                self.swing_sums += swing
                if self.cfg["max_swing_gap"]:
                    strayed = strayed | (gap > self.cfg["max_swing_gap"])
        carried = ev["shot"] * ev["ready"] * torch.exp(-(self.short / 3.0) ** 2) * (ev["shot_speed"] / 3.0).clamp(0.0, 1.0)
        reward = reward + self.cfg["air"] * carried + self.cfg["air_goal"] * (ev["scored"] & ~self.bounced)
        if self.cfg["low_driven"]:
            flat, top = power.flatness(self.ball_pos, self.ball_vel)
            self.apex = torch.where(ev["shot"], top, self.apex)
            hard = ((ev["shot_speed"] - 5.0) / 8.0).clamp(0.0, 1.0)  # a slow ball is flat too, but not driven
            reward = reward + self.cfg["low_driven"] * ev["shot"] * ~self.high * ev["ready"] * flat * hard
        self.episode_sums += terms

        timeout = self.episode_length_buf >= self.max_episode_length
        settled = self.episode_length_buf - self.kick_step > self.cfg["settle_s"] / self.dt
        done = ev["fell"] | strayed | timeout | (self.resolved & settled) | self.k.scene.get_error_envs_mask()
        self.extras = {"time_outs": (done & ~ev["fell"] & ~strayed).float()}
        self.prev_ball_vel, self.prev_ball_pos = self.ball_vel.clone(), self.ball_pos.clone()
        self.last_actions, self.last_dq = self.actions.clone(), self.dq.clone()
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
        foot_quat = self.robot.get_links_quat(self.feet_idx)
        toe = self.foot_pos + _rotate(foot_quat, self._foot_offset)
        foot_gap, foot = (self.ball_pos[:, None] - toe).norm(dim=-1).min(-1)
        base_gap = (self.ball_pos - self.base_pos)[:, :2].norm(dim=-1)
        touch = jump & ~near_line & (base_gap < 0.9)
        # A hard shot is 0.4 m away one control step after the boot last touched it, so where the step began counts as well.
        foot_touch = touch & (torch.minimum(foot_gap, self.prev_foot_gap) < 0.30)
        self.prev_foot_gap = foot_gap
        body = touch & ~foot_touch & ~self.touched_body
        self.touched_body |= body
        first = touch & ~self.kicked
        self.kicked |= first
        self.kick_step = torch.where(first, step, self.kick_step)
        # The inner side of the right boot is the +y axis of its link. The left foot earns nothing for technique.
        inner = _rotate(foot_quat[:, 1], self._y_axis) * (foot == 1)[:, None]
        self.inner_side = torch.where(first[:, None], inner, self.inner_side)
        line = torch.stack((-self.ball_pos[:, 0], self.target[:, 0] - self.ball_pos[:, 1]), -1)
        line = line / line.norm(dim=-1, keepdim=True).clamp_min(1e-3)
        if self.lead:
            # The foot starts far behind the ball anyway: only drawing it back behind the planted foot is a back-swing.
            planted = ((self.ball_pos - self.foot_pos[:, 0])[:, :2].norm(dim=-1) < 0.45) & (self.foot_pos[:, 0, 2] < 0.08)
            behind = 0.40 + ((self.foot_pos[:, 0] - self.foot_pos[:, 1])[:, :2] * line).sum(-1) * planted
        else:
            behind = ((self.ball_pos - self.foot_pos[:, 1])[:, :2] * line).sum(-1)
        self.back = torch.where(self.kicked, self.back, torch.maximum(self.back, behind))
        speed = self.ball_vel.norm(dim=-1)
        self.max_speed = torch.maximum(self.max_speed, speed)

        # Judge the shot once, shortly after contact, by predicting where the ball will cross the line.
        shot = (step - self.kick_step == SHOT_DELAY) & ~self.shot_done
        self.shot_done |= shot
        shot_speed = torch.zeros_like(speed)
        aim_dy, aim_dz = torch.full_like(speed, 10.0), torch.full_like(speed, 10.0)
        ids = shot.nonzero(as_tuple=True)[0]
        if len(ids):
            y, z, _, hit = self.ops.predict_crossing(self.ball_pos[ids], self.ball_vel[ids],
                                                       self.ball.get_ang()[ids])
            shot_speed[ids] = (self.ball_vel[ids, :2] * line[ids]).sum(-1)
            v = self.ball_vel[ids]
            self.inside[ids] = (v[:, :2] * self.inner_side[ids, :2]).sum(-1) / v[:, :2].norm(dim=-1).clamp_min(0.1)
            self.sidespin[ids] = self.ball.get_ang()[ids, 2]  # positive bends the ball to the left
            self.short[ids] = (-core.carry(self.ball_pos[ids], v, self.ball.get_ang()[ids])).clamp_min(0.0)
            aim_dy[ids] = torch.where(hit, (y - self.target[ids, 0]).abs(), 10.0)
            aim_dz[ids] = torch.where(hit, (z - self.target[ids, 1]).abs(), 10.0)

        # On its way the ball's vertical speed only grows at a bounce; a rolling ball stays at the ground.
        up_jump = (self.ball_vel[:, 2] - self.prev_ball_vel[:, 2] > 0.3) & (self.ball_pos[:, 2] < 0.5)
        flying = self.kicked & (step - self.kick_step >= SHOT_DELAY) & (self.ball_pos[:, 0] < 0) & ~self.resolved
        self.bounced |= flying & (up_jump | (self.ball_pos[:, 2] < BALL_RADIUS + 0.015))
        crossed = (self.prev_ball_pos[:, 0] < 0) & (self.ball_pos[:, 0] >= 0) & ~self.resolved
        frac = (-self.prev_ball_pos[:, 0] / (self.ball_pos[:, 0] - self.prev_ball_pos[:, 0]).clamp_min(1e-6))[:, None]
        at = (self.prev_ball_pos + frac * (self.ball_pos - self.prev_ball_pos))[:, 1:]
        inside = (at[:, 0].abs() < GOAL_WIDTH / 2) & (at[:, 1] < GOAL_HEIGHT)
        self.cross_yz = torch.where(crossed[:, None], at, self.cross_yz)
        self.cross_err = torch.where(crossed, (at - self.target).norm(dim=-1), self.cross_err)
        scored = crossed & inside & ~self.touched_body
        self.goal |= scored
        out = (self.ball_pos[:, 1].abs() > 20.0) | (self.ball_pos[:, 0] < -self.cfg["dist_max"] - 3.0)
        stopped = self.kicked & (speed < 0.05) & (step - self.kick_step > 10)
        self.resolved |= crossed | out | stopped
        up = 1 - 2 * (self.base_quat[:, 1] ** 2 + self.base_quat[:, 2] ** 2)
        fell = (self.base_pos[:, 2] < 0.45) | (up < 0.5)
        early, late = self.cfg["windup_s"]
        return dict(shot=shot, shot_speed=shot_speed, aim_dy=aim_dy, aim_dz=aim_dz, inside=self.inside,
                    sidespin=self.sidespin, scored=scored, body_touch=body, fell=fell,
                    ready=(((self.kick_step - self.lead) * self.dt - early) / (late - early)).clamp(0.0, 1.0),
                    backswing=((self.back - 0.46) / 0.25).clamp(0.0, 1.0))

    def get_observations(self):
        time_left = (1.0 - (self.episode_length_buf - self.lead) / self.kick_length).clamp_min(0.0)  # above 1 during a run-up
        obs = self.ops.compute_obs(self.base_pos, self.base_quat, self.base_ang, self.q, self.dq, self.k.default_q,
                                   self.last_actions, self.ball_pos, self.ball_vel, self.foot_pos, self.target,
                                   time_left, self.kicked)
        priv = torch.cat((obs, core.rotate_inverse(self.base_quat, self.base_vel), self.base_pos[:, 2:],
                          0.2 * self.foot_vel.flatten(1), self.foot_pos[:, :, 2], self.shot_done[:, None].float(),
                          self.dr), -1)
        if self.cfg["obs_noise"] > 0 and self.level >= self.cfg["randomize_from"]:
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
        high = self.high[ids]
        near = (self.cross_yz[ids, 1] - self.target[ids, 1]).abs() < 0.3
        top_hit = goal * near * high
        if high.any():
            share = high.float().mean().item()
            rate = top_hit.sum().item() / high.sum().item()
            self.top_rate += w * share * (rate - self.top_rate)
            step = c["level_step"] * w * share
            self.loft = min(1.0, max(0.0, self.loft + (step if self.top_rate > c["top_promote_at"] else -step if self.top_rate < c["top_demote_at"] else 0.0)))
        log = {f"reward/{k}": v for k, v in zip(core.REWARDS, self.episode_sums[ids].mean(0))}
        if self.cfg["style"]:
            log |= {f"reward/{k}": v for k, v in zip(style.TRACKING, self.style_sums[ids].mean(0))}
        if self.flow:
            log |= dict(zip(("reward/flow_unbroken", "reward/flow_through", "reward/flow_landed"), self.flow.sums[ids].mean(0)))
        if self.lead:
            full = self.full[ids]
            if full.any():
                share = full.float().mean().item()
                self.full_rate += w * share * ((goal * full).sum().item() / full.sum().item() - self.full_rate)
            log |= {"kick/full_rate": self.full_rate, "reward/track_path": self.path_sums[ids].mean(),
                    "reward/track_swing": self.swing_sums[ids].mean(), "reward/technique": self.form_sums[ids].mean(),
                    "kick/lean_deg": (self.lean[ids] * kicked).sum() / kicked.sum().clamp_min(1) * 57.3,
                    "kick/plant_behind_m": (self.plant[ids] * kicked).sum() / kicked.sum().clamp_min(1), "kick/length_s": self.episode_length_buf[ids].float().mean() * self.dt,
                    **{f"kick/{k}": (v[ids] * kicked).sum() / kicked.sum().clamp_min(1) for k, v in (("foot_speed", self.foot_speed), ("hip_rise_speed", self.rise), ("carry_speed", self.carried))},
                    "kick/low_apex_m": (self.apex[ids] * kicked * ~self.high[ids]).sum() / (kicked * ~self.high[ids]).sum().clamp_min(1)}
        ng = goal.sum().clamp_min(1)
        log |= {
            "kick/goal_rate": goal.mean(), "kick/air_goal_rate": (goal * ~self.bounced[ids]).mean(), "kick/touch_rate": kicked.mean(),
            "kick/fall_rate": self.fell[ids].float().mean(), "kick/ball_speed": self.max_speed[ids].mean(),
            "kick/aim_error_m": (self.cross_err[ids] * goal).sum() / ng,
            "kick/inside": self.inside[ids].mean(), "kick/sidespin": self.sidespin[ids].mean(),
            "kick/body_touch_rate": self.touched_body[ids].float().mean(),
            "kick/top_rate": self.top_rate, "kick/time_s": ((self.kick_step[ids] - self.lead) * kicked).sum() * self.dt / kicked.sum().clamp_min(1),
            "kick/stride_end_m": (self.foot_pos[ids, 0, :2] - self.foot_pos[ids, 1, :2]).norm(dim=-1).mean(),
            "kick/backswing_m": self.back[ids].mean(), "curriculum/loft": self.loft,
            "curriculum/level": self.level, "curriculum/attempts": float(self.attempts),
        }
        self.extras["log"] = self.last_log = log


def _rotate(quat, vec):
    w, u = quat[..., :1], quat[..., 1:]
    v = vec.expand_as(u)
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)
