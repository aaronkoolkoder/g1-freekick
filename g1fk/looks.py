"""Visual-only props for rendering: pitch lines and a goal net, built as single meshes."""
from pathlib import Path

import numpy as np
import trimesh

OUT = Path(__file__).resolve().parent.parent / "renders" / "props"


def _box(size, centre):
    return trimesh.creation.box(size, trimesh.transformations.translation_matrix(centre))


def _bar(a, b, r):
    return trimesh.creation.cylinder(r, segment=[a, b], sections=4)


def build_props():
    from .scene import GOAL_DEPTH, GOAL_HEIGHT, GOAL_WIDTH

    OUT.mkdir(parents=True, exist_ok=True)
    w = 0.06
    lines = [_box((w, 14.0, 0.004), (0, 0, 0.002))]  # goal line
    for depth, half in ((2.0, 2.6), (5.0, 5.0)):  # goal area and penalty area
        lines.append(_box((w, 2 * half, 0.004), (-depth, 0, 0.002)))
        lines += [_box((depth, w, 0.004), (-depth / 2, s * half, 0.002)) for s in (-1, 1)]
    net, r, step = [], 0.004, 0.13
    y0, h, d = GOAL_WIDTH / 2 + 0.04, GOAL_HEIGHT + 0.04, GOAL_DEPTH
    for y in np.linspace(-y0, y0, round(2 * y0 / step) + 1):
        net += [_bar((d, y, 0), (d, y, h), r), _bar((0, y, h), (d, y, h), r)]
    for z in np.linspace(0, h, round(h / step) + 1):
        net.append(_bar((d, -y0, z), (d, y0, z), r))
        net += [_bar((0, s * y0, z), (d, s * y0, z), r) for s in (-1, 1)]
    for x in np.linspace(0, d, round(d / step) + 1):
        net.append(_bar((x, -y0, h), (x, y0, h), r))
        net += [_bar((x, s * y0, 0), (x, s * y0, h), r) for s in (-1, 1)]
    out = []
    for name, parts, colour in (("lines", lines, (0.92, 0.95, 0.92)), ("net", net, (0.85, 0.87, 0.90))):
        path = OUT / f"{name}.obj"
        trimesh.util.concatenate(parts).export(path)
        out.append((path, colour))
    return out
