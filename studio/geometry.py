"""Presentation meshes, defined in local coordinates of simulated rigid bodies."""

from functools import lru_cache
from math import cos, pi, sin

import numpy as np
import trimesh as tm
from scipy.spatial.transform import Rotation

Z = (0.0, 0.0, 0.0)
I = np.eye(3)
X = Rotation.from_euler("x", 90, degrees=True).as_matrix()
Y = Rotation.from_euler("y", 90, degrees=True).as_matrix()
WHITE = "f8f8f6"
PEARL = "e6e8e9"
INK = "161c24"
STEEL = "abb5bf"
WARM = "d1aa80"


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def rgb(c):
    return (
        np.array(list(bytes.fromhex(c))) / 255 if isinstance(c, str) else np.asarray(c)
    )


def soft_normals(mesh, angle=46):
    # Keep machined edges sharp but smooth the curved surface between them.
    tri = mesh.triangles
    fn = mesh.face_normals
    vn = mesh.vertex_normals[mesh.faces]
    normals = np.where(
        (np.sum(vn * fn[:, None, :], axis=2) > np.cos(np.radians(angle)))[:, :, None],
        vn,
        fn[:, None, :],
    )
    # Planar end faces must not interpolate side normals across the cap.
    planar = np.abs(fn[:, 2]) > 0.9999999
    normals[planar] = fn[planar, None, :]
    return (
        tri.reshape(-1, 3),
        normals.reshape(-1, 3),
        np.arange(tri.shape[0] * 3).reshape(-1, 3),
    )


@lru_cache(maxsize=256)
def rounded(extents, rad):
    e = np.asarray(extents)
    rad = min(rad, min(e) * 0.493)
    if rad < 1e-6:
        return tm.creation.box(e)
    sphere = tm.creation.icosphere(subdivisions=2, radius=rad)
    pts = sphere.vertices
    pts = pts + np.sign(pts) * (e / 2 - rad)
    return tm.convex.convex_hull(pts)


@lru_cache(maxsize=256)
def ball(sizes):
    return tm.creation.icosphere(subdivisions=3).apply_scale(sizes)


def shell(w, d, height, r, bottom, top):
    # Ring loft with independent corner, base and lip rounding, dimensions in metres.
    profiles = []
    for a in np.linspace(-pi / 2, 0, 13):
        profiles.append((bottom * (1 - cos(a)), bottom * (1 + sin(a))))
    for a in np.linspace(0, pi / 2, 9):
        profiles.append((top * (1 - cos(a)), height - top + top * sin(a)))
    k = 24
    pts = []
    for off, z in profiles:
        for i, (dx, dy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
            for a in np.linspace(i * pi / 2, (i + 1) * pi / 2, k):
                pts.append(
                    [
                        dx * (w * 0.5 - r) + (r - off) * cos(a),
                        dy * (d * 0.5 - r) + (r - off) * sin(a),
                        z,
                    ]
                )
    rings = len(profiles)
    n = 4 * k
    faces = []
    for j in range(rings - 1):
        for i in range(n):
            l = j * n + i
            rr = j * n + (i + 1) % n
            faces.extend([(l, rr, l + n), (rr, rr + n, l + n)])
    for i in range(1, n - 1):
        last = n * (rings - 1)
        faces.extend([(0, i + 1, i), (last, last + i, last + i + 1)])
    return tm.Trimesh(pts, faces)


# One profile drives both the visible bud and the matching negative in each half.
BUD_HEAD = (
    ((0, 0, 0), (0.0086, 0.0081, 0.0079), WHITE, 0.155),
    ((0.004, 0.0003, 0.0009), (0.0065, 0.007, 0.0065), WHITE, 0.16),
    ((0.009, 0.0003, 0.0007), (0.003, 0.0068, 0.0058), "e5e6e7", 0.51),
    ((0.0114, 0, 0.0007), (0.0009, 0.0038, 0.0032), INK, 0.6),
)


def pod_cavity(lid):
    clearance = 0.00085 if lid else 0.00065
    unit_sphere = tm.creation.icosphere(subdivisions=4).vertices
    points = np.vstack(
        [
            unit_sphere * (np.array(radii) + clearance) + center
            for center, radii, _, _ in BUD_HEAD
        ]
    )
    if not lid:
        return tm.convex.convex_hull(points + [0.014, 0, 0.0355 - 0.0097])

    # Sweep the head past the lip about the hinge, expressed in the flipped lid mesh.
    pivot = points + [0.014, -0.014, 0.0355 - 0.0335]
    sweep = []
    for angle in np.linspace(0, 1.1, 21):
        cloud = pivot @ Rotation.from_euler("x", angle).as_matrix().T
        cloud = (cloud - [0, -0.014, 0.0146]) * [1, -1, -1]
        sweep.append(cloud[cloud[:, 2] <= 0.0147])
    return tm.convex.convex_hull(np.vstack(sweep))


def pod_shell(lid):
    height = 0.0144 if lid else 0.0235
    part = shell(0.060, 0.028, height, 0.012, 0.0108 if lid else 0.009, 0.0008)
    holes = [pod_cavity(lid)]
    if not lid:
        # A flared entrance guides the off-axis stem to the contact pad.
        bore = tm.creation.revolve(
            [
                [0, 0.0026],
                [0.0042, 0.0026],
                [0.0042, 0.011],
                [0.0059, 0.022],
                [0, 0.022],
            ],
            sections=80,
        )
        holes.append(bore.apply_translation([0.011, 0, 0]))
    mirror = [hole.copy().apply_scale([-1, 1, 1]) for hole in holes]
    return tm.boolean.difference([part, *holes, *mirror], engine="manifold")


def letter_mesh(letter):
    import shapely as sh

    path = {
        "J": [
            [(-0.021, 0.04), (0.021, 0.04)],
            [(0, 0.04), (0, -0.018)]
            + [
                (-0.0165 + 0.0165 * cos(a), -0.018 + 0.0195 * sin(a))
                for a in np.linspace(0, -pi, 44)
            ],
        ],
        "E": [
            [(-0.025, 0.04), (-0.025, -0.04), (0.025, -0.04)],
            [(-0.025, 0.04), (0.025, 0.04)],
            [(-0.025, 0), (0.018, 0)],
        ],
        "P": [
            [(-0.024, -0.04), (-0.024, 0.04), (0.006, 0.04)]
            + [
                (0.006 + 0.020 * cos(t), 0.019 + 0.021 * sin(t))
                for t in np.linspace(pi / 2, -pi / 2, 44)
            ]
            + [(-0.024, -0.002)]
        ],
        "A": [
            [(-0.028, -0.04), (-0.003, 0.04), (0.003, 0.04), (0.028, -0.04)],
            [(-0.018, -0.012), (0.018, -0.012)],
        ],
    }
    # Correct the J stem to match the physical grasp line on the right.
    path["J"][1] = [(0.021, 0.04), (0.021, -0.017)] + [
        (-0.002 + 0.023 * cos(a), -0.017 + 0.023 * sin(a))
        for a in np.linspace(0, -pi, 40)
    ]
    poly = sh.union_all(
        [
            sh.LineString(s).buffer(0.006, quad_segs=12, cap_style="round")
            for s in path[letter]
        ]
    )
    poly = poly.buffer(0.002).buffer(-0.002)
    return tm.creation.extrude_polygon(
        poly, height=0.0076, engine="earcut"
    ).apply_translation([0, 0, -0.0035])


class Geometry:
    def __init__(self, m, task):
        self.m = m
        self.task = task
        self.v = []
        self.f = []
        self.n = 0
        if task == "penspin":
            from .hand import build

            self.box(
                0, (0, 0.04, -0.026), (1.65, 0.72, 0.044), "ad7a57", 0.006, 0.67, 1
            )
            self.box(0, (0, 0.01, -0.002), (0.39, 0.30, 0.004), "39434a", 0.002, 0.7, 3)
            for x in (-0.185, 0.185):
                self.box(
                    0,
                    (x, 0.01, 0.00003),
                    (0.0005, 0.26, 0.00012),
                    "788186",
                    0.00005,
                    0.67,
                    3,
                )
            for y in (-0.124, 0.144):
                self.box(
                    0,
                    (0, y, 0.00003),
                    (0.37, 0.0005, 0.00012),
                    "788186",
                    0.00005,
                    0.67,
                    3,
                )
            self.panel(0.42)
            # Machined calibration rings in the pad around the wrist.
            for rad in [0.071, 0.072, 0.097]:
                self.add(
                    0,
                    tm.creation.torus(
                        rad, 0.00022, major_sections=192, minor_sections=6
                    ),
                    (0, 0.025, 0),
                    "727c80",
                    0.56,
                    3,
                )
            for i in range(60):
                a = pi * i / 30
                self.box(
                    0,
                    (0.093 * cos(a), 0.025 + 0.093 * sin(a), 0.00003),
                    (0.005 if i % 5 == 0 else 0.002, 0.0006, 0.00005),
                    "838d93",
                    0,
                    0.45,
                    3,
                    Rotation.from_euler("z", a).as_matrix(),
                )
            build(self)
            return
        self.base(m)
        if task == "airpods":
            self.earphones()
        if task in ("jepa", "tracking"):
            for ch, c in zip("JEPA", ["246ee8", "31ad67", "ec493c", "ffa918"]):
                self.add(ch, letter_mesh(ch), Z, c, 0.27)
                top = letter_mesh(ch).copy()
                top.vertices[:, 2] = top.vertices[:, 2] * 0.08 + 0.00412
                self.add(ch, top, Z, np.minimum(rgb(c) * 1.045, 1), 0.29)
        if task == "marker":
            self.markers()

    def emit(self, bid, v, n, idx, color, rough, kind):
        data = np.empty((len(v), 12), dtype="f")
        data[:, :3] = v
        data[:, 3] = bid
        data[:, 4:7] = n
        data[:, 7] = rough
        data[:, 8:11] = rgb(color)
        data[:, 11] = kind
        self.v.append(data)
        self.f.append((idx + self.n).astype("uint32"))
        self.n += len(v)

    def add(self, b, mesh, p, color, rough=0.35, kind=0, rot=I, smooth=False):
        if smooth:
            v, n, f = mesh.vertices, mesh.vertex_normals, mesh.faces
        else:
            v, n, f = soft_normals(mesh)
        self.emit(
            self.m.body(b).id if isinstance(b, str) else b,
            v @ rot.T + np.asarray(p),
            n @ rot.T,
            f,
            color,
            rough,
            kind,
        )

    def box(self, b, p, size, c, r=0.001, rough=0.4, kind=0, rot=I):
        self.add(b, rounded(tuple(size), r), p, c, rough, kind, rot)

    def ell(self, b, p, s, c, rough=0.28, kind=0, rot=I):
        self.add(b, ball(tuple(s)), p, c, rough, kind, rot, True)

    def cyl(self, b, p, r, h, c, rough=0.3, kind=0, rot=I):
        self.add(b, tm.creation.cylinder(r, h, sections=64), p, c, rough, kind, rot)

    def base(self, m):
        for i in range(m.ngeom):
            g = m.geom(i)
            b = int(m.geom_bodyid[i])
            name = m.body(b).name
            if g.rgba[3] < 0.05 or g.group[0] == 3:
                continue
            if name in ["cup", "red", "navy", "J", "E", "P", "A", "bud", "lid", "case"]:
                continue
            p = g.pos
            rot = Rotation.from_quat(np.roll(g.quat, -1)).as_matrix()
            c = g.rgba[:3]
            r = 0.47
            tag = 0
            if (
                name == "world"
                and self.task in ("jepa", "tracking", "marker", "cube")
                and (g.name == "mast" or p[2] > 0.5)
            ):
                continue
            if name == "world" and abs(p[0]) > 0.59 and p[2] > 0.1:
                continue
            if g.name == "back":
                self.panel(p[1] - 0.016)
                continue
            if g.name == "desk":
                self.box(b, p, g.size * 2, WARM, 0.006, 0.72, 1)
                if self.task == "airpods":
                    self.box(
                        b,
                        (0.093, 0.249, -0.0021),
                        (0.41, 0.236, 0.0044),
                        "43515e",
                        0.002,
                        0.7,
                        3,
                    )
                continue
            if (
                name == "world"
                and g.name not in ["mast", "rail"]
                and i >= 2
                and max(g.size) > 0.35
            ):
                c = "c5c6c6"
            if g.type[0] == 7:
                mat = m.mat(int(g.matid[0])).name if g.matid[0] >= 0 else ""
                if mat:
                    c = {
                        "gray_mat": "dde1e4",
                        "white_mat": "f6f7f7",
                        "red_mat": "373d47",
                        "light_gray_mat": "d5d9de",
                        "dark_gray_mat": "4c525b",
                        "black_mat": "171a21",
                        "darker_gray_mat": "242931",
                        "light_medium_gray_mat": "bcc3cd",
                    }.get(mat, "26313d")
                    if name.endswith(("link7", "link8")):
                        c = "252c35"
                    if name.endswith("link6"):
                        c = "424954"
                    if name.endswith("base_link"):
                        c = "383e47"
                    if mat in ["light_medium_gray_mat", "dark_gray_mat"]:
                        tag = 2
                elif self.task == "airpods":
                    if c[2] > 0.5 and c[0] < 0.3:
                        c = "2d4d74"
                    elif max(c) < 0.15:
                        c = "252d37"
                r = 0.36
                j = int(g.dataid[0])
                a = m.mesh_vertadr[j]
                k = m.mesh_vertnum[j]
                u = m.mesh_faceadr[j]
                nf = m.mesh_facenum[j]
                verts = m.mesh_vert[a : a + k]
                nn = m.mesh_normal[m.mesh_normaladr[j] : m.mesh_normaladr[j] + k]
                self.emit(
                    b, verts @ rot.T + p, nn @ rot.T, m.mesh_face[u : u + nf], c, r, tag
                )
                continue
            if name in ["cube", "layer"]:
                if g.group[0] == 2:
                    size = g.size * 2
                    size = np.where(size < 0.001, 0.0011, size - 0.0015)
                    self.box(b, p, size, c, 0.00049, 0.24, rot=rot)
                else:
                    self.box(b, p, g.size * 2, "14171b", 0.0016, 0.35, rot=rot)
                continue
            if self.task == "reacher":
                if g.name == "ground":
                    self.box(0, (0, 0, -0.018), (1.6, 1.6, 0.035), "e2e1da", 0.006)
                    for rad in [0.05, 0.1, 0.15, 0.2]:
                        self.add(
                            0,
                            tm.creation.torus(
                                rad, 0.00047, major_sections=144, minor_sections=8
                            ),
                            (0, 0, -0.00045),
                            "94979b",
                        )
                    continue
                if g.name.startswith("side"):
                    continue
                if g.name == "target":
                    for ring in [0.014, 0.023]:
                        self.add(
                            b, tm.creation.torus(ring, 0.001), [0, 0, -0.009], "e95132"
                        )
                    c = "f13814"
                if g.name == "link0":
                    c = "334863"
                if g.name == "link1":
                    c = "3772be"
                if g.name in ("link0", "link1"):
                    self.cyl(b, (0, 0, 0.002), 0.014, 0.023, "313e50")
                    self.cyl(b, (0, 0, 0.0145), 0.01, 0.003, STEEL, 0.25, 2)
                    self.cyl(b, (0, 0, 0.0165), 0.004, 0.002, INK)
                if g.name == "fingertip":
                    c = "21c7a6"
            if self.task == "pendulum":
                if g.name == "cart":
                    self.box(0, (0, 0.36, 0.25), (5, 0.12, 3), "53606a", 0.01)
                    for i in range(-10, 11):
                        self.box(
                            0,
                            (i * 0.1, 0.296, 0.26),
                            (0.0024, 0.001, 0.79),
                            "637179",
                            0,
                        )
                        self.box(
                            0, (0, 0.295, i * 0.1), (2, 0.001, 0.0024), "637179", 0
                        )
                    self.box(0, (0, 0.294, 0.31), (0.002, 0.001, 0.83), "cfdbdb", 0)
                    for side in (-1, 1):
                        self.box(
                            0,
                            (side * 1.0, 0, -0.045),
                            (0.10, 0.18, 0.16),
                            "4b5864",
                            0.015,
                            0.29,
                            2,
                        )
                        self.box(
                            0,
                            (side * 1.0, 0, 0.034),
                            (0.056, 0.136, 0.013),
                            "eb8547",
                            0.005,
                        )
                    self.box(0, (0, 0, -0.16), (5, 3, 0.07), WARM, 0.01, 0.58, 1)
                    self.box(b, (0, 0, 0), (0.35, 0.21, 0.18), "303e52", 0.035)
                    self.cyl(b, (0, -0.115, 0), 0.067, 0.03, STEEL, 0.26, 2, X)
                    self.cyl(b, (0, -0.15, 0), 0.032, 0.012, INK, 0.26, 0, X)
                    self.cyl(b, (0, -0.159, 0), 0.015, 0.009, "ef8848", 0.26, 2, X)
                    for side in (-1, 1):
                        for z in (-0.05, 0.05):
                            self.cyl(
                                b,
                                (0.14 * side, -0.106, z),
                                0.008,
                                0.007,
                                STEEL,
                                0.26,
                                2,
                                X,
                            )
                    continue
                if g.name == "rail":
                    c = STEEL
                    tag = 2
                if g.name == "cpole":
                    self.cyl(b, (0, 0, 0.3), 0.023, 0.6, STEEL, 0.24, 2)
                    self.ell(b, (0.001, 0, 0.6), (0.053,) * 3, "f2542c")
                    continue
            if self.task == "atari":
                if g.name == "court":
                    self.box(0, (0, 0, -0.021), (0.69, 0.39, 0.028), "18243a", 0.02)
                    self.box(0, (0, 0, -0.006), (0.325, 0.269, 0.012), "0b1830", 0.006)
                    for x in [-0.146, 0.146]:
                        self.box(
                            0, (x, 0, 0.001), (0.001, 0.237, 0.002), "4e7099", 0.0002
                        )
                    for y in [-0.116, 0.116]:
                        self.box(
                            0, (0, y, 0.001), (0.292, 0.0009, 0.002), "4e7099", 0.0002
                        )
                    for i in range(-13, 14):
                        self.box(
                            0,
                            (i * 0.01, 0, 0.0001),
                            (0.004, 0.001, 0.0005),
                            "526784",
                            0,
                        )
                    continue
                if name.startswith("tile_"):
                    self.box(b, p, g.size * 2, c, 0.0011, 0.26)
                    self.box(
                        b,
                        (0, 0.00175, 0.00260),
                        (0.0118, 0.00042, 0.00013),
                        c,
                        0.00005,
                        0.28,
                        4,
                    )
                    continue
                if name.startswith("spark_"):
                    self.box(b, p, g.size * 2, c, 0.00022, 0.25, 6, rot)
                    continue
                if g.name in ["bat", "signal"] or name == "extensions":
                    tag = 4
            if g.type[0] == 6:
                self.box(b, p, g.size * 2, c, 0.00175, r, tag, rot)
            elif g.type[0] == 5:
                self.cyl(b, p, g.size[0], g.size[1] * 2, c, r, tag, rot)
            elif g.type[0] == 3:
                self.add(
                    b,
                    tm.creation.capsule(
                        radius=g.size[0], height=g.size[1] * 2, count=[16, 24]
                    ),
                    p,
                    c,
                    r,
                    tag,
                    rot,
                    True,
                )
            elif g.type[0] == 2:
                self.ell(b, p, [g.size[0]] * 3, c, r, tag)
            elif g.type[0] == 4:
                self.ell(b, p, g.size, c, r, tag, rot)
        for side in ["L", "R"]:
            if self.task not in ("airpods", "penspin", "pendulum", "reacher", "atari"):
                wrist = side + "_link6"
                for sy in (-1, 1):
                    self.cyl(
                        wrist, (-0.052, 0.029 * sy, 0.0578), 0.0056, 0.003, "1b222a"
                    )
                    self.cyl(
                        wrist,
                        (-0.052, 0.029 * sy, 0.0595),
                        0.0037,
                        0.001,
                        "3a5a74",
                        0.16,
                        2,
                    )
                    self.ell(
                        wrist,
                        (-0.051, 0.029 * sy, 0.0602),
                        (0.0007,) * 3,
                        "8cddff",
                        0.15,
                        4,
                    )
                self.box(wrist, (-0.052, 0, 0.0577), (0.004, 0.027, 0.001), "252a31")
                for t in range(4):
                    self.cyl(
                        wrist,
                        (-0.052, 0.005 * t - 0.0075, 0.0583),
                        0.0014,
                        0.0005,
                        "657081",
                        0.22,
                        2,
                    )

    def panel(self, y):
        self.box(0, (0, y + 0.024, 0.25), (3.8, 0.045, 2.4), "293439", 0.004, 0.78)
        for i in range(-10, 11):
            x = i * 0.15
            self.box(
                0,
                (x, y - 0.005, 0.24),
                (0.146, 0.011, 1.35),
                "444f58" if i % 3 else "374149",
                0.003,
                0.64,
            )
            if i % 4 == 1:
                self.box(
                    0, (x, y - 0.016, 0.44), (0.033, 0.016, 1.12), "1a2028", 0.004, 0.4
                )
                self.box(
                    0,
                    (x, y - 0.025, 0.44),
                    (0.014, 0.002, 1.08),
                    "b8dcee",
                    0.0008,
                    0.36,
                    6,
                )
        self.box(
            0, (0, y - 0.022, 0.022), (3.68, 0.041, 0.046), "1d252c", 0.005, 0.34, 2
        )
        if self.task in ("penspin", "airpods", "cube"):
            self.box(
                0,
                (0, y - 0.043, 0.032),
                (3.65, 0.002, 0.0032),
                "efad6c",
                0.0008,
                0.4,
                6,
            )
        self.box(
            0, (0, y - 0.018, 0.127), (3.68, 0.01, 0.009), "1a2226", 0.002, 0.43, 2
        )
        for x in (-0.28, 0.38):
            self.box(
                0, (x, y - 0.025, 0.075), (0.11, 0.028, 0.046), "2a3138", 0.004, 0.52
            )
            for i in range(6):
                self.ell(
                    0,
                    (x + i * 0.012 - 0.03, y - 0.039, 0.075),
                    (0.0024, 0.0007, 0.0024),
                    "dfaa60" if i % 3 == 0 else "78cacc",
                    0.45,
                    4,
                )

    def markers(self):
        c = "40756c"
        self.add(
            "cup",
            tm.creation.annulus(r_min=0.033, r_max=0.0367, height=0.090, sections=100),
            (0, 0, 0.046),
            c,
            0.23,
        )
        self.cyl("cup", (0, 0, 0.003), 0.0365, 0.006, c)
        self.add(
            "cup",
            tm.creation.torus(0.0348, 0.00195),
            (0, 0, 0.091),
            "7ea699",
            0.21,
            0,
            I,
            True,
        )
        for i in range(68):
            a = 2 * pi * i / 68
            self.cyl(
                "cup",
                (0.0366 * cos(a), 0.0366 * sin(a), 0.046),
                0.00047,
                0.079,
                c,
                0.39,
            )
        for b, c in [("navy", "2042a0"), ("red", "ec332e")]:
            self.cyl(b, Z, 0.00855, 0.138, WHITE, rot=X)
            for y, r, h, col in [
                (0.053, 0.0089, 0.031, c),
                (-0.060, 0.0087, 0.016, c),
                (-0.045, 0.0086, 0.002, c),
                (0.035, 0.00861, 0.0012, INK),
                (0.068, 0.0085, 0.002, c),
            ]:
                self.cyl(b, (0, y, 0), r, h, col, rot=X)
            self.box(b, (0, 0.048, 0.0097), (0.004, 0.032, 0.0017), c, 0.0007)
            for i in range(11):
                self.box(
                    b,
                    (0, -0.033 + i * 0.00145, 0.00859),
                    (0.007, 0.00055, 0.00013),
                    INK,
                    0,
                )

    def earphones(self):
        self.box("case", (0, 0, 0.0035), (0.088, 0.07, 0.007), "232833", 0.003, 0.54)
        self.box("case", (0, 0, 0.0087), (0.066, 0.033, 0.004), STEEL, 0.0017, 0.3, 2)
        self.add("case", pod_shell(False), (0, 0, 0.0097), WHITE, 0.16)
        self.add(
            "lid",
            pod_shell(True),
            (0, -0.014, 0.0146),
            WHITE,
            0.16,
            0,
            Rotation.from_euler("x", pi).as_matrix(),
        )
        self.box(
            "case", (0, 0.0137, 0.033), (0.029, 0.0027, 0.004), STEEL, 0.0011, 0.22, 2
        )
        self.cyl("case", (0, 0.014, 0.0334), 0.0015, 0.028, "9099a1", 0.22, 2, Y)
        self.ell("case", (0, -0.014, 0.026), (0.0012, 0.00033, 0.0012), "476963")
        self.ell(
            "case", (0, -0.01425, 0.026), (0.00085, 0.00025, 0.00085), "66ef96", 0.3, 4
        )
        self.ell("case", (0, -0.01395, 0.033), (0.008, 0.00034, 0.001), "8d9394")
        for s in (-1, 1):
            self.ell(
                "case",
                (0.011 * s, 0, 0.0126),
                (0.0035, 0.0035, 0.00055),
                "c19750",
                0.2,
                2,
            )
        for b, s, origin in [("case", -1, (-0.014, 0, 0.0355)), ("bud", 1, Z)]:

            def at(x, y, z, origin=origin, s=s):
                return np.array(origin) + (x * s, y, z)

            for center, radii, material, rough in BUD_HEAD:
                self.ell(b, at(*center), radii, material, rough)
            self.cyl(b, at(-0.003, 0, -0.011), 0.00325, 0.0205, WHITE, 0.155)
            self.ell(
                b, at(-0.003, 0, -0.0209), (0.00325, 0.00325, 0.00145), STEEL, 0.26, 2
            )
            self.ell(b, at(-0.003, -0.00315, -0.018), (0.00055, 0.0003, 0.0009), INK)
            self.ell(
                b, at(0.002, -0.00764, 0.0022), (0.003, 0.00054, 0.00145), INK, 0.44
            )
            self.ell(
                b, at(-0.003, 0, 0.0073), (0.0023, 0.0011, 0.00052), "141b24", 0.38
            )
            self.ell(b, at(-0.0068, -0.0037, 0.0004), (0.0014, 0.00145, 0.00145), INK)
