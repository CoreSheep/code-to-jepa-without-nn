"""RGB paddle control for one wall. Input coordinates are ALE pixels."""

from collections import deque

import numpy as np

ROWS, COLS = 6, 18


def read_court(rgb):
    play = rgb[32:189, 8:152, 0]
    cells = play[25:61].reshape(ROWS, 6, COLS, 8)
    tiles = np.count_nonzero(cells, axis=(1, 3)) > 24
    # The ball takes the color of the scanline inside the wall.
    moving = play != 0
    moving[25:61] &= ~tiles.repeat(6, axis=0).repeat(8, axis=1)
    dots = np.flatnonzero(moving)
    ball = None
    if len(dots):
        y, x = np.divmod(dots, 144)
        ball = (float(x.mean() + 8), float(y.mean() + 32))
    bat = np.flatnonzero(rgb[191, 8:152, 0] > 172)
    px = float(bat.mean() + 8) if len(bat) else 79.5
    return px, ball, tiles


def fold(x):
    """Reflect the ball center across both sidelines, including hidden edge frames."""
    return 152.5 - abs((x - 6.5) % 292 - 146)


def plan(landing, slope, tiles, incoming, stale):
    # Approximate the two safe contact zones, 2 px either side of center.
    # Trace the outgoing ray and its return from the ceiling. Prefer channels
    # through the wall and hits near the middle of a brick.
    best = -1
    offset = 0
    for side in (-1, 1):
        if not (12 < landing - side * 2 < 147):
            continue
        value = 0
        for i in range(2 * ROWS):
            row = ROWS - 1 - i if i < ROWS else i - ROWS
            travel = 93 + 6 * i if i < ROWS else 176 + 6 * row
            x = fold(landing + side * slope * travel)
            col = min(COLS - 1, max(0, int((x - 8) // 8)))
            if tiles[row, col]:
                value = (
                    10
                    + (5 - row)
                    + abs(col - 8.5) * 0.3
                    - abs(x - (11.5 + 8 * col)) * 0.2
                )
                break
        # Break repeated orbits. Alternate a bank and a continuation if the
        # predicted shots have failed to remove anything for several returns.
        if side == incoming:
            value += 1
        if stale >= 4 and side == (-incoming if stale % 5 in (0, 2) else incoming):
            value += 20
        if value > best:
            best = value
            offset = 2 * side
    return offset


class Player:
    def __init__(self):
        self.flight = deque(maxlen=9)
        self.paddle = None
        self.target = 79.5
        self.missing = 10
        self.drive = 0
        self.landing = None
        self.offset = 0
        self.direction = 0
        self.returns = 0
        self.stale = 0
        self.left = ROWS * COLS

    def aim(self, x, y, tiles):
        x0, y0 = self.flight[0]
        slope = (x - x0) / (y - y0)
        if len(self.flight) >= 3:
            # Snap noisy pixel velocities to the observed speed bands. In
            # the fast phase the ball travels 16 by 27 pixels in 8 frames.
            magnitude = min(
                (0.25, 2 / 3, 1, 1.5, 2, 16 / 27), key=lambda v: abs(v - abs(slope))
            )
            if (y - y0) / len(self.flight) > 2.8:
                magnitude = 16 / 27
            slope = np.sign(slope) * magnitude
        dest = x + slope * (187.8 - y)
        land = fold(dest)
        if (
            self.landing is None
            or abs(land - self.landing) > 2
            or (len(self.flight) == 8 and y < 144)
        ):
            self.landing = land
            incoming = np.sign(slope) * (1 if 6.5 <= dest <= 152.5 else -1)
            self.offset = plan(land, abs(slope), tiles, incoming, self.stale)
            self.target = land - self.offset

    def action(self, px, ball, tiles):
        velocity = px - self.paddle if self.paddle is not None else 0
        self.paddle = px
        if ball is None:
            self.missing += 1
            if self.missing > 4:
                self.flight.clear()
                self.direction = 0
                self.landing = None
                self.drive = 0
                return 1
        else:
            x, y = ball
            if self.flight:
                x1, y1 = self.flight[-1]
                dx, dy = x - x1, y - y1
                if dy * self.direction < 0:
                    if y1 > 178:
                        self.returns += 1
                        left = tiles.sum()
                        self.stale = self.stale + 1 if left == self.left else 0
                        self.left = left
                    self.flight.clear()
                    self.landing = None
                if dy:
                    self.direction = dy
                if dy > 0 and y > 96:
                    if self.flight and (
                        dx * (x - self.flight[0][0]) < 0 or self.missing
                    ):
                        self.flight.clear()
                    if self.flight and y < 185:
                        self.aim(x, y, tiles)
                elif dy < 0:
                    self.target = 0.65 * x + 0.35 * 79.5
            self.missing = 0
            self.flight.append(ball)
        # One frame of input lag plus coasting. Brake early to avoid overshoot.
        err = self.target - px - 0.88 * velocity - 5.7 * self.drive
        limit = 2.9 if ball and ball[1] < 150 else 3.8
        self.drive = 1 if err > limit else -1 if err < -limit else 0
        return {0: 0, 1: 2, -1: 3}[self.drive]
