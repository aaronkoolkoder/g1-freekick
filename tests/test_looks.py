"""The drawn pitch has the measurements of the Laws of the Game."""
import numpy as np

from g1fk import looks


def test_pitch_lines():
    v = looks.pitch_lines().vertices
    on = lambda x, y: (np.linalg.norm(v[:, :2] - [x, y], axis=1) < 0.02).any()
    for side in (-1, 1):
        assert on(-16.5, side * 20.16)  # penalty area: 16.5 m from each post, 16.5 m deep
        assert on(-5.5, side * 9.16)  # goal area
        assert on(0, side * 34)  # touchlines
    outside = v[(v[:, 0] < -17) & (np.abs(v[:, 1]) < 10)]
    distance = np.linalg.norm(outside[:, :2] - [-11, 0], axis=1)
    assert np.isclose(distance.max(), 9.15, atol=0.01) and distance.min() > 9.15 - looks.LINE_WIDTH - 0.01  # the arc
    assert v[:, 2].max() < 0.01  # flat: only drawn, never part of the physics
