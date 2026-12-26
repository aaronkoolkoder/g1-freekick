"""What gives a kick its power, taken from studies of football players, and the two kinds of shots it is used for.

The recorded kick the robot learned from is a soft one: its foot moves at 6.6 m/s, those of professionals at 18 to 24 m/s (Shinkai et
al.). So around the strike the robot is freed from the recording and paid for these instead:

- Foot speed at contact decides the ball's speed. It builds up from the hip through the knee to the foot (Kellis and Katis 2007).
- The standing leg pushes the hip of the kicking leg up as the lower leg swings through. Players taught to do this shot 26.3 instead of
  25.1 m/s (Augustus et al. 2016).
- The body moves on through the ball: energy flows from the standing leg and trunk through the pelvis into the kicking leg
  (Augustus et al. 2021).
"""
import torch

FOOT_FROM, FOOT_FULL = 8.0, 18.0  # m/s of the ankle towards the target just before contact
RISE_FULL = 0.5  # m/s upwards, about the 3 to 4 cm players rise during the swing, scaled to the robot
CARRY_FULL = 1.2  # m/s, pelvis towards the target at contact
WEIGHTS = (12.0, 4.0, 4.0)  # foot, rise, carry

STRIKE_MID, STRIKE_HALF = -0.07, 0.25  # s after contact, half width of the time in which the recording does not count: backswing to follow-through
FLAT_SCALE = 0.5  # m


def strike_window(phase):
    """1 around the strike, 0 during the run-up and once the leg has come down. phase is the time after contact in s."""
    return torch.exp(-(((phase - STRIKE_MID) / STRIKE_HALF) ** 4))


def strike_reward(foot_speed, rise, carry):
    """Paid once at contact. All in m/s."""
    parts = torch.stack(((foot_speed - FOOT_FROM) / (FOOT_FULL - FOOT_FROM), rise / RISE_FULL, carry / CARRY_FULL), -1).clamp(0.0, 1.0)
    return (parts * parts.new_tensor(WEIGHTS)).sum(-1)


def lowest_arc(dist):
    """Highest point (m) of the flattest shot that still gets to the goal through the air when hit at about 17 m/s."""
    return 0.11 + 0.0065 * dist**2


def flatness(ball_pos, ball_vel):
    """1 for a low-driven ball, falling to 0 for one that is lobbed into the bottom corner. Returns it and the highest point in m."""
    top = ball_pos[:, 2] + ball_vel[:, 2].clamp_min(0.0) ** 2 / (2 * 9.81)
    over = (top - lowest_arc(ball_pos[:, :2].norm(dim=-1))).clamp_min(0.0)
    return torch.exp(-((over / FLAT_SCALE) ** 2)), top
