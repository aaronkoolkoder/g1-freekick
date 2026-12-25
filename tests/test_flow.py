"""The continuous-kick reward on made-up foot paths."""
import torch

from g1fk.flow import FOLLOW_S, THROUGH, UNBROKEN, Flow

DT = 0.02


def play(speeds, contact, ball_speed=9.0):
    """Moves the foot along the shot line with these speeds; contact is the step at which it meets the ball."""
    f, ids = Flow(1, "cpu"), torch.arange(1)
    ball, target = torch.tensor([[-4.0, 0.0, 0.11]]), torch.tensor([[1.0, 1.3]])
    f.reset(ids, ball, target)
    x, total = -sum(speeds[:contact]) * DT, torch.zeros(2)
    for i, v in enumerate(speeds):
        x += v * DT
        pos = torch.cat((f.home + x * f.line, torch.zeros(1, 1)), -1)
        vel = torch.cat((v * f.line, torch.zeros(1, 1)), -1)
        shot = torch.tensor([float(i == contact + 2)])
        total += f.rewards(pos, vel, torch.tensor([i >= contact]), torch.tensor([(i - contact) * DT]), shot, shot * ball_speed)[0]
    return total


BACK = [-2.0] * 8


def test_smooth_swing_earns_everything():
    r = play(BACK + [1, 2, 3, 4, 5, 5, 5, 4, 4, 3, 3, 2, 2, 1, 0, -1, -1], 14)
    assert torch.allclose(r, torch.tensor([UNBROKEN, THROUGH]), atol=0.05)


def test_hesitation_costs_the_first_part():
    assert play(BACK + [1, 2.6, 1.0, 1.0, 3, 5, 5, 4], 14)[0] < 0.02 * UNBROKEN


def test_stopping_at_the_ball_costs_the_second_part():
    assert play(BACK + [1, 2, 3, 4, 5, 5, 3, 0, 0, 0, 0], 14)[1] == 0


def test_an_earlier_practice_swing_does_not_count():
    r = play([1, 3, 1] + BACK + [1, 2, 3, 4, 5, 5, 5, 4, 3], 17)
    assert r[0] > 0.95 * UNBROKEN


def test_second_swing_and_late_reach_earn_nothing_more():
    once = [1, 2, 3, 4, 5, 5, 5, 4, 3, 2]
    assert torch.allclose(play(BACK + once + [-3, -3, 3, 3], 14)[1], play(BACK + once, 14)[1], atol=1e-4)
    late = [0] * (int(FOLLOW_S / DT) + 1) + [5] * 8
    assert play(BACK + [1, 2, 3, 4, 5, 5] + late, 14)[1] == 0


def test_a_tap_earns_little():
    assert play(BACK + [1, 1, 1, 1, 1, 1, 1], 14, ball_speed=0.3)[0] < 0.11 * UNBROKEN
