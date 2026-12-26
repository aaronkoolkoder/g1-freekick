"""Visual-only set for rendering: a dark gridded room with the lines of a football pitch, a goal net, a panelled football and a target ring."""
import os
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "renders" / "props" / os.environ.get("G1FK_PROPS", "")  # one folder per render process
FLOOR, WALL, LINE = (44, 44, 46), (62, 62, 65), (84, 84, 88)
ROOM = (-39.0, 9.0, -38.0, 38.0, 6.0)  # x min, x max, y min, y max, height
LINE_WIDTH, PITCH_WIDTH = 0.12, 68.0  # m; the lines must be as wide as the posts
GOAL_AREA, PENALTY_AREA, PENALTY_SPOT, ARC_RADIUS = 5.5, 16.5, 11.0, 9.15  # m from the goal line; the arc is centred on the spot


def _grid(name, base, line, px=1024, cells=2):
    """A square tile with `cells` grid squares per side."""
    img = np.full((px, px, 3), base, np.uint8)
    step, half = px // cells, 4
    for i in range(cells + 1):
        c = i * step
        img[max(0, c - half):c + half] = line
        img[:, max(0, c - half):c + half] = line
    path = OUT / name
    Image.fromarray(img).save(path)
    return path


def _football(name="football.png", w=2048):
    """Longitude-latitude map of the classic 32-panel ball: 12 black pentagons, 20 white hexagons, thin seams."""
    ico = trimesh.creation.icosahedron()
    pent = ico.vertices / np.linalg.norm(ico.vertices, axis=1, keepdims=True)
    hexa = ico.triangles_center / np.linalg.norm(ico.triangles_center, axis=1, keepdims=True)
    lon, lat = np.meshgrid((np.arange(w) + 0.5) / w * 2 * np.pi, np.pi / 2 - (np.arange(w // 2) + 0.5) / (w // 2) * np.pi)
    d = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), -1)
    # Distances to the face planes of a truncated icosahedron: the nearest plane along d owns the point.
    phi = (1 + 5**0.5) / 2
    r_hex = phi**2 * 3**0.5 / 2  # centre to hexagon and pentagon faces, for edge length 1
    r_pent = 0.5 * ((125 + 41 * 5**0.5) / 10) ** 0.5
    score = np.concatenate((d @ pent.T / r_pent, d @ hexa.T / r_hex), -1)
    top = np.partition(score, -2, axis=-1)
    owner = score.argmax(-1)
    img = np.where((owner < 12)[..., None], (22, 22, 24), (238, 238, 236)).astype(np.uint8)
    img[(top[..., -1] - top[..., -2]) < 0.006] = (70, 70, 72)
    path = OUT / name
    Image.fromarray(img).save(path)
    return path


def _textured(name, verts, faces, uv):
    path = OUT / name
    mesh = trimesh.Trimesh(verts, faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.new("RGB", (4, 4)))
    mesh.export(path)
    return path


def _sphere(radius, rows=48, cols=96):
    v, u = np.meshgrid(np.linspace(0, 1, rows + 1), np.linspace(0, 1, cols + 1), indexing="ij")
    lat, lon = np.pi / 2 - v * np.pi, u * 2 * np.pi
    p = radius * np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), -1).reshape(-1, 3)
    i = np.arange(rows)[:, None] * (cols + 1) + np.arange(cols)
    a, b, c, e = i.ravel(), (i + 1).ravel(), (i + cols + 1).ravel(), (i + cols + 2).ravel()
    return p, np.concatenate((np.stack((a, c, b), -1), np.stack((b, c, e), -1))), np.stack((u.ravel(), 1 - v.ravel()), -1)


def _walls():
    x0, x1, y0, y1, h = ROOM
    corners = [(x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    verts, faces, uv = [], [], []
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        n, length = len(verts), abs(bx - ax) + abs(by - ay)
        verts += [(ax, ay, 0), (bx, by, 0), (bx, by, h), (ax, ay, h)]
        uv += [(0, 0), (length / 2, 0), (length / 2, h / 2), (0, h / 2)]
        faces += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
    return np.array(verts, float), np.array(faces), np.array(uv, float)


def _box(size, centre):
    return trimesh.creation.box(size, trimesh.transformations.translation_matrix(centre))


def _bar(a, b, r):
    return trimesh.creation.cylinder(r, segment=[a, b], sections=4)


def _arc(centre, radius, start, stop, width, top):
    """Flat curved line of the given width around `centre`, from angle `start` to `stop` in rad."""
    a = np.linspace(start, stop, max(2, round(abs(stop - start) * radius / 0.1)))
    ring = lambda r: np.column_stack((centre[0] + r * np.cos(a), centre[1] + r * np.sin(a), np.full(len(a), top)))
    i, n = np.arange(len(a) - 1), len(a)
    faces = np.concatenate((np.stack((i, i + n, i + n + 1), -1), np.stack((i, i + n + 1, i + 1), -1)))
    return trimesh.Trimesh(np.vstack((ring(radius - width / 2), ring(radius + width / 2))), faces, process=False)


def pitch_lines(top=0.004):
    """Markings of the attacking end of a 68 m wide pitch, measured as in the Laws of the Game: to the outside of each line."""
    from .scene import GOAL_WIDTH

    w, wide, parts = LINE_WIDTH, PITCH_WIDTH / 2, []
    line = lambda x0, x1, y0, y1: parts.append(_box((x1 - x0, y1 - y0, top), ((x0 + x1) / 2, (y0 + y1) / 2, top / 2)))
    # The goal is modelled with its posts centred on x = 0, so the goal line is too.
    line(-w / 2, w / 2, -wide, wide)
    for depth, half in ((GOAL_AREA, GOAL_WIDTH / 2 + GOAL_AREA), (PENALTY_AREA, GOAL_WIDTH / 2 + PENALTY_AREA)):
        line(-depth, -depth + w, -half, half)
        for y in (-half, half - w):
            line(-depth, 0, y, y + w)
    for y in (-wide, wide - w):
        line(ROOM[0], 0, y, y + w)
    parts.append(trimesh.creation.cylinder(w, top, transform=trimesh.transformations.translation_matrix((-PENALTY_SPOT, 0, top / 2))))
    out = np.arccos((PENALTY_AREA - PENALTY_SPOT) / ARC_RADIUS)
    parts.append(_arc((-PENALTY_SPOT, 0), ARC_RADIUS - w / 2, np.pi - out, np.pi + out, w, top))
    for s in (-1, 1):
        parts.append(_arc((0, s * wide), 1 - w / 2, np.pi, np.pi + s * np.pi / 2, w, top))
    return trimesh.util.concatenate(parts)


def _net():
    from .scene import GOAL_DEPTH, GOAL_HEIGHT, GOAL_WIDTH

    net, r, step = [], 0.003, 0.13
    y0, h, d = GOAL_WIDTH / 2 + 0.04, GOAL_HEIGHT + 0.04, GOAL_DEPTH
    for y in np.linspace(-y0, y0, round(2 * y0 / step) + 1):
        net += [_bar((d, y, 0), (d, y, h), r), _bar((0, y, h), (d, y, h), r)]
    for z in np.linspace(0, h, round(h / step) + 1):
        net.append(_bar((d, -y0, z), (d, y0, z), r))
        net += [_bar((0, s * y0, z), (d, s * y0, z), r) for s in (-1, 1)]
    for x in np.linspace(0, d, round(d / step) + 1):
        net.append(_bar((x, -y0, h), (x, y0, h), r))
        net += [_bar((x, s * y0, 0), (x, s * y0, h), r) for s in (-1, 1)]
    return trimesh.util.concatenate(net)


def floor_surface():
    import genesis as gs

    OUT.mkdir(parents=True, exist_ok=True)
    return gs.surfaces.Rough(diffuse_texture=gs.textures.ImageTexture(image_path=str(_grid("floor.png", FLOOR, LINE))))


def add_props(scene):
    """Adds the set to a Genesis scene. Returns the football skin and target ring, which the renderer moves itself."""
    import genesis as gs

    from .scene import BALL_RADIUS

    image = lambda p: gs.surfaces.Rough(diffuse_texture=gs.textures.ImageTexture(image_path=str(p)), double_sided=True)
    mesh = lambda p, surface, fixed=True: scene.add_entity(
        gs.morphs.Mesh(file=str(p), fixed=fixed, collision=False, convexify=False, decimate=False), surface=surface)
    mesh(_textured("walls.obj", *_walls()), image(_grid("wall.png", WALL, (92, 92, 96))))
    plain = {}
    for name, m in (("lines", pitch_lines()), ("net", _net()),
                    ("ring", trimesh.creation.torus(0.13, 0.012))):
        plain[name] = OUT / f"{name}.obj"
        m.export(plain[name])
    mesh(plain["lines"], gs.surfaces.Rough(color=(0.8, 0.8, 0.8), double_sided=True))
    mesh(plain["net"], gs.surfaces.Rough(color=(0.42, 0.42, 0.44)))
    ring = mesh(plain["ring"], gs.surfaces.Emission(color=(1.0, 0.38, 0.12)), fixed=False)
    ball = mesh(_textured("football.obj", *_sphere(BALL_RADIUS)), image(_football()), fixed=False)
    return ball, ring
