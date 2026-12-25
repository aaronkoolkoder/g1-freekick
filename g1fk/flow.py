"""Optional reward for one continuous kick: no hesitation on the way to the ball, and a leg that follows through."""
import torch

UNBROKEN, THROUGH = 6.0, 6.0  # full reward per kick for each part, compare "inside" in core.REWARDS
DIP_SCALE = 0.7  # m/s that the foot may lose during the forward swing before most of the reward is gone
FOLLOW_S = 0.35  # s after contact in which the follow-through counts
NEAR, FAR = 0.15, 0.45  # m past the ball's first position: where the follow-through starts to pay and where it is complete


class Flow:
    """Follows the right foot's speed and position along the line from the ball's first position to the target."""

    def __init__(self, n, device):
        z = lambda *s: torch.zeros((n, *s), device=device)
        self.home, self.line = z(2), z(2)
        self.peak, self.dip, self.reach, self.sums = z(), z(), z(), z(2)

    def reset(self, ids, ball, target):
        line = torch.stack((-ball[:, 0], target[:, 0] - ball[:, 1]), -1)
        self.home[ids], self.line[ids] = ball[:, :2], line / line.norm(dim=-1, keepdim=True)
        self.peak[ids], self.dip[ids], self.reach[ids], self.sums[ids] = 0.0, 0.0, 0.0, 0.0

    def rewards(self, foot_pos, foot_vel, kicked, since, shot, shot_speed):
        """foot_pos, foot_vel: right foot (N, 3); since: s after contact; shot: the step that judges the kick. Returns (N, 2)."""
        speed = (foot_vel[:, :2] * self.line).sum(-1)
        # Going backwards starts a new swing, so only the last one before contact is judged.
        back = ~kicked & (speed < 0)
        self.peak = torch.where(back, 0.0, torch.where(kicked, self.peak, torch.maximum(self.peak, speed)))
        self.dip = torch.where(back, 0.0, torch.where(kicked, self.dip, torch.maximum(self.dip, self.peak - speed)))
        struck = (shot_speed / 3.0).clamp(0.0, 1.0)
        unbroken = shot * struck * torch.exp(-(self.dip / DIP_SCALE) ** 2)
        # Only new ground pays, so holding the leg out or swinging it twice earns nothing more.
        past = ((foot_pos[:, :2] - self.home) * self.line).sum(-1)
        reach = ((past - NEAR) / (FAR - NEAR)).clamp(0.0, 1.0)
        reach = torch.where(kicked & (since < FOLLOW_S), torch.maximum(self.reach, reach), self.reach)
        through, self.reach = reach - self.reach, reach
        terms = torch.stack((UNBROKEN * unbroken, THROUGH * through), -1)
        self.sums += terms
        return terms
