"""Rewards for a powerful strike and for low-driven shots."""
import math

import torch

from g1fk import core, power


def shot(dist, speed, degrees):
    a = math.radians(degrees)
    return torch.tensor([[-dist, 0.0, 0.11]]), torch.tensor([[speed * math.cos(a), 0.0, speed * math.sin(a)]])


def test_the_recording_counts_outside_the_strike_only():
    w = power.strike_window(torch.tensor([-0.4, -0.3, 0.0, 0.05, 0.4]))
    assert (w[[0, 1, 4]] < 0.01).all() and (w[[2, 3]] > 0.99).all()


def test_strike_reward_grows_with_each_part_and_is_capped():
    pay = lambda *v: power.strike_reward(*torch.tensor(v)[:, None]).item()
    base = pay(12.0, 0.1, 0.3)
    assert pay(14.0, 0.1, 0.3) > base and pay(12.0, 0.3, 0.3) > base and pay(12.0, 0.1, 0.8) > base
    assert pay(50.0, 9.0, 9.0) == sum(power.WEIGHTS) and pay(0.0, -1.0, -1.0) == 0


def test_low_driven_shots_are_flat_and_still_carry():
    for dist, degrees in ((11, 14), (18, 20), (20, 23)):
        pos, vel = shot(dist, 18.0, degrees)
        flat, top = power.flatness(pos, vel)
        assert flat > 0.8, (dist, top)
        assert core.carry(pos, vel, torch.zeros(1, 3)) > -0.3  # and gets there through the air
    lob, top = power.flatness(*shot(18, 16.0, 29))
    assert lob < 0.3 and top > 3
