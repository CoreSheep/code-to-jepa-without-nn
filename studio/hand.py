"""Machined shells over the physical finger links. All dimensions below in mm."""

from math import cos, pi, sin

import numpy as np
from scipy.spatial.transform import Rotation

from trinkle.tasks.pen.hand import FINGERS, TL, thumb_origin

CERAMIC = "e9e8e2"
BLACK = "15191d"
GUN = "323a43"
TI = "a2aab2"
BRASS = "e99141"
FLEX = "28282b"
I = np.eye(3)
X = Rotation.from_euler("x", 90, degrees=True).as_matrix()
Y = Rotation.from_euler("y", 90, degrees=True).as_matrix()


def build(g):
    def mm(a):
        return np.array(a) * 0.001

    def box(b, p, d, c, r=0.6, k=0, a=0.32, rot=I):
        g.box(b, mm(p), mm(d), c, r * 0.001, a, k, rot)

    def rod(b, p, r, l, c, k=2, a=0.24, rot=I):
        g.cyl(b, mm(p), r * 0.001, l * 0.001, c, a, k, rot)

    def oval(b, p, d, c, k=0, a=0.38):
        g.ell(b, mm(p), mm(d), c, a, k)

    def screw(b, p, r, sign):
        x, y, z = p
        rod(b, p, r, 0.65, BLACK, rot=Y)
        rod(b, (x + 0.34 * sign, y, z), r * 0.8, 0.32, TI, rot=Y)
        rod(b, (x + 0.52 * sign, y, z), r * 0.36, 0.08, BLACK, rot=Y)

    def axle(b, z, r, w):
        rod(b, (0, 0, z), r, w, BLACK, rot=Y)
        for s in (-1, 1):
            rod(b, (s * w * 0.49, 0, z), r * 0.83, 0.52, TI, rot=Y)
            rod(b, (s * w * 0.51, 0, z), r * 0.66, 0.55, GUN, rot=Y)
            screw(b, (s * w * 0.53, 0, z), r * 0.41, s)

    # Radial flange, rotating cuff and four metacarpal rails.
    b = "palm"
    for z, r, h, c, k in [
        (3, 48, 6, BLACK, 0),
        (7, 45, 2, TI, 2),
        (11, 38, 7, GUN, 2),
        (17, 34, 6, BLACK, 0),
        (20, 33.6, 1, BRASS, 2),
        (23, 33, 5, TI, 2),
        (30, 31, 9, GUN, 2),
        (38, 29, 8, FLEX, 5),
    ]:
        rod(b, (0, 25, z), r, h, c, k)
    for i in range(60):
        a = i * pi / 30
        rod(b, (31 * cos(a), 25 + 31 * sin(a), 30), 0.38, 7, BLACK)
    for i in range(4):
        rod(b, (0, 25, 37 + 2.6 * i), 29.5, 1.3, BLACK, 0)
    box(b, (0, 25, 72), (75, 27, 64), GUN, 11, 2, 0.42)
    box(b, (0, 28, 69), (80, 25, 53), CERAMIC, 10)
    box(b, (0, 33, 94), (83, 17, 30), CERAMIC, 7)
    box(b, (0, 12, 76), (71, 9, 48), FLEX, 4, 5, 0.64)
    box(b, (0, 7, 71), (39, 2.4, 28), BLACK, 1)
    for i in range(10):
        box(b, (0, 5.75, 62 + 2 * i), (30, 1, 1.1), GUN, 0.36, 2)
    for s in [-1, 1]:
        for z in [55, 88]:
            screw(b, (39.9 * s, 25, z), 2.6, s)
    # Opposable thumb saddle. The actual articulation sits at its lateral edge.
    origin = np.array(thumb_origin()) * 1000
    oval(b, (-32, 9, 84), (17, 18, 23), CERAMIC)
    box(
        b,
        (-38, 1, 89),
        (20, 38, 25),
        GUN,
        8,
        2,
        0.4,
        Rotation.from_euler("x", -0.57).as_matrix(),
    )
    oval(b, origin, (11, 11, 11), BLACK)
    for j, (base, lengths) in enumerate(FINGERS.values()):
        x, y, z = np.array(base) * 1000
        box(b, (x, 25, 94), (18, 20, 37), CERAMIC, 5)
        box(b, (x, 15, 92), (14, 6, 33), FLEX, 2.8, 5, 0.57)
        for dz in range(5):
            box(b, (x, 11.9, 84 + dz * 3.6), (10, 1, 1.35), BLACK, 0.44)
        rod(b, (x, y, z - 8), 8, 13, GUN)
        rod(b, (x, y, z - 7), 8.28, 1.4, TI)
    for name, lengths in [*((n, ls) for n, (_, ls) in FINGERS.items()), ("thumb", TL)]:
        thumb = name == "thumb"
        for i, length in enumerate(lengths):
            b = name + str(i)
            l = length * 1000
            w = (18, 16, 15)[i] if thumb else (15.8, 14.4, 13.4)[i]
            r = w * 0.45
            axle(b, 0, r, w + 0.36)
            box(b, (0, 0, l * 0.49), (w * 0.84, w * 0.78, l * 0.89), GUN, 3.8, 2)
            cap = l - 6 if i < 2 else l - 5
            # Split impact-resistant phalanx housings, flexible pads and inlay.
            box(b, (0, 1.7, (cap + 4) * 0.5), (w, w * 0.75, cap - 1), CERAMIC, 3.65)
            box(
                b,
                (0, -w * 0.31, (cap + 4) * 0.5),
                (w * 0.81, w * 0.38, cap - 2),
                FLEX,
                2.4,
                5,
                0.59,
            )
            if i < 2:
                for s in [-1, 1]:
                    box(b, (s * w * 0.48, 0.6, l / 2), (1.2, 3, l * 0.36), TI, 0.5, 2)
                    screw(b, (s * w * 0.5, 0.8, l * 0.42), 1.32, s)
                for j in range(5 if i == 0 else 3):
                    box(
                        b,
                        (0, -w * 0.495, l * 0.33 + 2.8 * j),
                        (w * 0.64, 0.7, 0.76),
                        BLACK,
                        0.26,
                    )
                rod(b, (0, 0, l - 7), w * 0.461, 1.16, BRASS if i == 0 else TI)
            else:
                if thumb:
                    # Rounded thumb pulp and a flat silicone contact patch at z = l + 10.
                    oval(b, (0, 0, l + 0.7), (9.5, 9.6, 9.2), FLEX, 5, 0.58)
                    box(b, (0, 0, l + 6.0), (17.8, 17.8, 8.0), FLEX, 3.9, 5, 0.58)
                    box(b, (0, 7.3, l - 1.1), (12.5, 4.9, 13.8), CERAMIC, 2.4)
                    box(b, (0, 9.75, l - 2.7), (7.1, 0.24, 1.2), GUN, 0.11, 2)
                    box(b, (0, 9.89, l - 2.7), (5, 0.15, 0.58), "8ed4e4", 0.06, 4)
                else:
                    oval(b, (0, 0, l), (7.42, 7.42, 7.42), FLEX, 5, 0.6)
                    box(b, (0, 4.95, l - 2.7), (11.3, 5.1, 13.5), CERAMIC, 2.42)
                    box(b, (0, 7.52, l - 4), (5, 0.25, 1.2), GUN, 0.11, 2)
                    box(b, (0, 7.68, l - 4), (3.3, 0.16, 0.51), "8ed4e4", 0.06, 4)
    # A balanced pen mod. The two collars touch the thumb while the ends coast.
    b = "pen"
    rod(b, (0, 0, 0), 4.7, 175, "e5e0d5", 0, 0.26, Y)
    rod(b, (0, 0, 0), 5.27, 10, GUN, 2, 0.3, Y)
    for side, c in [(-1, "1a539e"), (1, "ef5c22")]:

        def band(x, r, l, color, k=0, rough=0.3, side=side):
            rod(b, (side * x, 0, 0), r, l, color, k, rough, Y)

        oval(b, (side * 5, 0, 0), (5.7,) * 3, GUN, 5)

        band(12, 4.78, 1.1, TI, 2)
        band(15, 4.74, 0.44, BLACK)
        band(51, 4.76, 0.81, c)
        band(54, 4.76, 0.41, c)
        band(65, 4.83, 16, c)
        band(59, 4.9, 0.85, TI, 2)
        band(78, 5.18, 13, BLACK, 5, 0.62)
        for j in range(7):
            band(72.5 + j * 1.72, 5.25, 0.78, GUN, 5)
        band(85, 5.21, 2.1, TI, 2)
        band(88, 5.21, 4.1, c)
        band(90.5, 5.1, 1.1, BLACK, 2)
        oval(b, (side * 91, 0, 0), (0.77, 4.65, 4.65), TI, 2)
