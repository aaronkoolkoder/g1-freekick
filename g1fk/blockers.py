"""Optional opponents for evaluation: a static defensive wall and a scripted goalkeeper.

The policy never observes them and was not trained against them. Both are bodies the ball collides with. They are placed
or moved between physics substeps, so to the solver they are always standing still when the ball arrives.
"""
import math

import torch

import genesis as gs

from . import core

PLAYER_HALF = (0.08, 0.15, 0.66)  # half depth, width and height of a player, the 1.32 m of the robot
KEEPER_HALF = (0.12, 0.22, 0.94)  # a grown-up goalkeeper of 1.88 m, for the full-size goal
GLOVE_HALF = (0.05, 0.14, 0.14)
CONTACT = (0.01, 1.0)  # time constant and damping ratio: firm and dead, a football contact would let fast balls sink through
AWAY = 30.0  # parking spot for wall players that are not used
# Reaction delay (s) and top speed (m/s) of the keeper's body, and of its gloves relative to the body.
# My own estimates for people: "medium" needs about 1 s from the middle of the goal to a ball in a corner.
KEEPERS = {"easy": (0.35, 2.5), "medium": (0.25, 3.5), "hard": (0.18, 4.5)}


def keeper_level(text):
    """(delay, speed) from a preset name or "0.2,2.5"; None stays None."""
    if text is None or text in KEEPERS:
        return KEEPERS.get(text)
    delay, speed = map(float, text.split(","))
    return delay, speed


def chase(pos, vel, goal, top_speed, accel, dt):
    """One step towards goal with limited speed and acceleration, braking in time to stop there. Any dimension."""
    to = goal - pos
    dist = to.norm(dim=-1, keepdim=True)
    want = torch.minimum((2 * accel * dist).sqrt(), dist / dt).clamp_max(top_speed) * to / dist.clamp_min(1e-9)
    change = want - vel
    vel = vel + change * (accel * dt / change.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp_max(1.0)
    return pos + vel * dt, vel


def box_gap(point, centre, half, angle=None):
    """Distance from points to boxes, which may be turned by angle around the x axis."""
    d = point - centre
    if angle is not None:
        c, s = angle.cos(), angle.sin()
        d = torch.stack((d[..., 0], c * d[..., 1] + s * d[..., 2], c * d[..., 2] - s * d[..., 1]), -1)
    return (d.abs() - torch.tensor(half, device=d.device)).clamp_min(0.0).norm(dim=-1)


def _body(scene, name):
    from .scene import ROOT

    return scene.add_entity(gs.morphs.MJCF(file=str(ROOT / f"assets/blockers/{name}.xml"), pos=(AWAY, 0, 0),
                                           batch_fixed_verts=True), material=gs.materials.Rigid(friction=0.6))


class Blocker:
    """Shared bookkeeping. poses is (N, bodies, 7), position and quaternion of every body, as the renderer needs it."""

    def build(self, k):
        self.k, n = k, k.n_envs
        self.touched = torch.zeros(n, dtype=torch.bool, device=gs.device)  # the ball has hit it
        self.poses = torch.zeros(n, len(self.bodies), 7, device=gs.device)
        self.poses[..., 0], self.poses[..., 3] = AWAY, 1.0

    def place(self, ids=None):
        """Sends the stored poses to the simulator."""
        for i, body in enumerate(self.bodies):
            p = self.poses[:, i] if ids is None else self.poses[ids, i]
            body.set_pos(p[:, :3], envs_idx=ids, zero_velocity=False)
            body.set_quat(p[:, 3:], envs_idx=ids, zero_velocity=False)


class Wall(Blocker):
    """Players side by side covering the near-post side of the goal.

    Real walls stand 9.15 m from the ball, about 37% of the way for a 25 m free kick. The shots here are too short for
    that distance even at robot scale (6.7 m), so the wall keeps the share of the way instead, but at least 1.2 m so that
    the kicker does not run into it. As in the rules there is no wall for short shots, here under 3 m.
    """

    SHARE, MIN_GAP, MIN_SHOT, SPACING = 0.37, 1.2, 3.0, 0.31

    def __init__(self, scene, players):
        self.bodies = [_body(scene, "player") for _ in range(players)]

    def build(self, k):
        super().build(k)
        self.covers = torch.zeros_like(self.touched)  # it stands in the straight line to the aim point
        self.present = torch.zeros_like(self.touched)

    def reset(self, ids, ball, target):
        from .scene import GOAL_WIDTH

        goal_side = torch.where(torch.rand(len(ids), device=ball.device) < 0.5, -1.0, 1.0)
        near = torch.where(ball[:, 1].abs() > 0.05, ball[:, 1].sign(), goal_side)  # straight on: a random side
        start = ball[:, :2]
        dist = start.norm(dim=-1)
        ahead = -start / dist[:, None]
        gap = (self.SHARE * dist).clamp_min(self.MIN_GAP)[:, None]
        across = torch.stack((ahead[:, 1], -ahead[:, 0]), -1) * near[:, None]  # away from the near post

        def at_wall(y):  # where the line from the ball to (0, y) passes the wall
            line = torch.stack((-start[:, 0], y - start[:, 1]), -1)
            return start + line * gap / (line * ahead).sum(-1, keepdim=True)

        edge = at_wall(near * GOAL_WIDTH / 2)
        yaw, here = torch.atan2(ahead[:, 1], ahead[:, 0]), dist >= self.MIN_SHOT
        width = 2 * PLAYER_HALF[1] + (len(self.bodies) - 1) * self.SPACING
        for i in range(len(self.bodies)):
            xy = edge + across * (PLAYER_HALF[1] + i * self.SPACING)
            self.poses[ids, i] = torch.stack((torch.where(here, xy[:, 0], AWAY), xy[:, 1], torch.zeros_like(yaw),
                                              (yaw / 2).cos(), 0 * yaw, 0 * yaw, (yaw / 2).sin()), -1)
        aim = ((at_wall(target[:, 0]) - edge) * across).sum(-1)
        self.covers[ids], self.present[ids] = here & (aim > -0.11) & (aim < width + 0.11), here
        self.touched[ids] = False
        self.place(ids)

    def before_substep(self):
        ball = self.k.ball.get_pos()
        for i in range(len(self.bodies)):
            p = self.poses[:, i]
            c, s = 1 - 2 * p[:, 6] ** 2, 2 * p[:, 3] * p[:, 6]
            d = ball - p[:, :3]
            local = torch.stack((c * d[:, 0] + s * d[:, 1], c * d[:, 1] - s * d[:, 0], d[:, 2] - PLAYER_HALF[2]), -1)
            self.touched |= box_gap(local, torch.zeros_like(local), PLAYER_HALF) < 0.13


class Keeper(Blocker):
    """Slides along the goal line to where the ball should pass and stretches its gloves towards it.

    It acts on the ball's state from `delay` seconds ago, starts once that ball moves, and extrapolates it with the
    project's own flight model. It never sees the aim point or anything later. Speed, acceleration and reach are limited.
    """

    X, REACH = -0.30, 0.90  # in front of the line; shoulder to gloves, 2.4 m above the ground at full stretch
    SHOULDER, LOWEST, READY = 1.50, 0.50, 1.10  # shoulder height standing, when diving low, and crouched while waiting

    def __init__(self, scene, delay, speed):
        self.delay, self.speed, self.accel = delay, speed, speed / 0.3  # top speed after 0.3 s
        self.bodies = [_body(scene, "keeper"), _body(scene, "gloves")]

    def build(self, k):
        super().build(k)
        self.dt = k.scene.dt
        try:
            from . import kernels
            self.predict = kernels.predict_crossing if gs.device.type == "cuda" else core.predict_crossing
        except ImportError:  # CUDA kernels not built
            self.predict = core.predict_crossing
        self.memory = max(1, round(self.delay / self.dt))
        n, d = k.n_envs, gs.device
        self.seen = torch.zeros(self.memory + 1, n, 9, device=d)
        self.tick = 0
        self.y, self.vy = torch.zeros(n, 1, device=d), torch.zeros(n, 1, device=d)
        self.reach, self.v_reach = torch.zeros(n, 2, device=d), torch.zeros(n, 2, device=d)  # gloves from shoulder, y z
        self.goal_y, self.goal_reach = torch.zeros(n, 1, device=d), torch.zeros(n, 2, device=d)
        self.rest = torch.tensor([0.0, -0.35], device=d)
        self.shoulder, self.v_shoulder = torch.full((n, 1), self.READY, device=d), torch.zeros(n, 1, device=d)
        self.reacting = torch.zeros_like(self.touched)

    def reset(self, ids, ball, target):
        from .scene import GOAL_WIDTH

        # Start on the bisector of the shooting angle, like a real keeper.
        lines = [torch.stack((-ball[:, 0], s * GOAL_WIDTH / 2 - ball[:, 1]), -1) for s in (-1, 1)]
        mid = sum(v / v.norm(dim=-1, keepdim=True) for v in lines)
        self.y[ids] = (ball[:, 1] + (self.X - ball[:, 0]) * mid[:, 1] / mid[:, 0])[:, None].clamp(0.8 - GOAL_WIDTH / 2, GOAL_WIDTH / 2 - 0.8)
        self.goal_y[ids], self.vy[ids], self.v_reach[ids] = self.y[ids], 0.0, 0.0
        self.reach[ids], self.goal_reach[ids], self.touched[ids] = self.rest, self.rest, False
        self.reacting[ids] = False
        self.shoulder[ids], self.v_shoulder[ids] = self.READY, 0.0
        still = torch.zeros(len(ids), 9, device=ball.device)
        still[:, :3] = ball
        self.seen[:, ids] = still
        self._pose()
        self.place(ids)

    def _pose(self):
        a = torch.atan2(self.reach[:, 1], self.reach[:, 0])
        zero, y = torch.zeros_like(a), self.y[:, 0]
        self.angle = a
        self.poses[:, 0] = torch.stack((zero + self.X, y, zero, zero + 1, zero, zero, zero), -1)
        self.poses[:, 1] = torch.stack((zero + self.X - 0.14, y + self.reach[:, 0], self.shoulder[:, 0] + self.reach[:, 1],
                                        (a / 2).cos(), (a / 2).sin(), zero, zero), -1)

    def _decide(self, old):
        """Aim for the predicted crossing of the plane of the gloves, from what was visible a delay ago."""
        from .scene import GOAL_WIDTH

        moving = old[:, 3:6].norm(dim=-1) > 0.5
        ids = moving.nonzero(as_tuple=True)[0]
        if len(ids) == 0:
            return
        pos = old[ids, :3].clone()
        pos[:, 0] -= self.X - 0.14
        y, z, _, hit = self.predict(pos, old[ids, 3:6], old[ids, 6:9])
        ids, y, z = ids[hit], y[hit], z[hit]
        side = GOAL_WIDTH / 2 - 0.4
        self.goal_y[ids] = y[:, None].clamp(-side, side)
        self.goal_reach[ids] = torch.stack((y, z), -1)  # absolute, made relative to the moving shoulder in advance()
        self.reacting[ids] = True

    def before_substep(self):
        k, slot = self.k, self.tick % (self.memory + 1)
        ball = k.ball.get_pos()
        self.seen[slot] = torch.cat((ball, k.ball.get_vel(), k.ball.get_ang()), -1)
        self.touched |= box_gap(ball, self.poses[:, 0, :3] + torch.tensor([0, 0, KEEPER_HALF[2]], device=ball.device),
                                KEEPER_HALF) < 0.13
        self.touched |= box_gap(ball, self.poses[:, 1, :3], GLOVE_HALF, self.angle) < 0.13
        if self.tick % max(1, round(0.02 / self.dt)) == 0:
            self._decide(self.seen[(slot + 1) % (self.memory + 1)])
        self.tick += 1
        self.advance()
        if self.moved:
            self.place()

    def advance(self):
        """Moves body and gloves one substep, within their limits."""
        self.y, self.vy = chase(self.y, self.vy, self.goal_y, self.speed, self.accel, self.dt)
        height = torch.where(self.reacting[:, None], self.goal_reach[:, 1:].clamp(self.LOWEST, self.SHOULDER), self.READY)
        self.shoulder, self.v_shoulder = chase(self.shoulder, self.v_shoulder, height, self.speed, self.accel, self.dt)
        shoulder = torch.cat((self.y, self.shoulder), -1)
        want = torch.where(self.reacting[:, None], self.goal_reach - shoulder, self.rest)
        want = want * (self.REACH / want.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_max(1.0)
        want[:, 1] = torch.maximum(want[:, 1], 0.15 - self.shoulder[:, 0])
        self.reach, self.v_reach = chase(self.reach, self.v_reach, want, self.speed, self.accel, self.dt)
        self.reach = self.reach * (self.REACH / self.reach.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_max(1.0)
        self._pose()
        self.moved = bool(((self.vy.abs() > 1e-4).any() | (self.v_shoulder.abs() > 1e-4).any() | (self.v_reach.abs() > 1e-4).any()).item())
