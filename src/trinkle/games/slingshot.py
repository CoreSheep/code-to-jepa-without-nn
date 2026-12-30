"""Bank shots off the walls, then catch the returning ball in a moving sling."""

from math import cos, pi, sqrt
from random import Random

from trinkle import Output, Task, Trial

WIDTH, HEIGHT, FPS = 960, 540, 60
BALL_RADIUS, TARGET_RADIUS = 10, 23
LAUNCH_Y, HALF_SPAN = 438, 54
SHOTS = 7
GRAVITY, SPEED, TRAVEL = 900, 840, 470
FLIGHT = 2 * SPEED * FPS // GRAVITY  # Exactly 112 frames at these settings.
PULL, RELEASE = 18, 5
OMEGA = pi * FPS / (2 * RELEASE)


def play(act, seed, record=None):
    """Emit one initial screen-space snapshot, then one per tick at 60 Hz.

    Aim is the horizontal launch velocity in px/s. During free flight only
    catch_x matters. The player gets no information about subsequent targets.
    """
    rng = Random(seed)
    launcher_x = x = rng.uniform(180, WIDTH - 180)
    y = LAUNCH_Y
    score = catches = shots = bounces = bank_hits = 0

    def snapshot(phase):
        if record is not None:
            record(
                {
                    "x": x,
                    "y": y,
                    "launcher_x": launcher_x,
                    "target_x": tx,
                    "target_y": ty,
                    "phase": phase,
                    "hit": hit,
                    "score": score,
                    "catches": catches,
                    "shots": shots,
                    "bounces": bounces,
                }
            )

    def control(vx, vy):
        return act(
            x=x,
            y=y,
            vx=vx,
            vy=vy,
            launcher_x=launcher_x,
            target_x=tx,
            target_y=ty,
            vertical_speed=vertical_speed,
        )

    for _ in range(SHOTS):
        tx, ty = rng.uniform(75, WIDTH - 75), rng.uniform(85, 235)
        # Conservation of energy gives the vertical speed at the visible target height.
        vertical_speed = sqrt(SPEED**2 - 2 * GRAVITY * (LAUNCH_Y - ty))
        hit = False
        if not shots:
            snapshot("pull")
        vx = control(0, 0)["aim"]
        origin = x
        for frame in range(1, PULL + 1):
            t = (1 - cos(pi * frame / PULL)) / 2
            x = origin + (launcher_x - vx / OMEGA - origin) * t
            y = LAUNCH_Y + SPEED / OMEGA * t
            snapshot("pull")
        # A quarter spring cycle reaches equilibrium at launch velocity (vx, -SPEED).
        for frame in range(1, RELEASE + 1):
            stretch = cos(OMEGA * frame / FPS) / OMEGA
            x, y = launcher_x - vx * stretch, LAUNCH_Y + SPEED * stretch
            snapshot("release")
        shots += 1
        before = bounces
        for frame in range(1, FLIGHT + FPS):
            t = (frame - 1) / FPS
            if frame <= FLIGHT:
                target = control(vx, GRAVITY * t - SPEED)["catch_x"]
                step = TRAVEL / FPS
                launcher_x += max(-step, min(step, target - launcher_x))
                launcher_x = max(HALF_SPAN, min(WIDTH - HALF_SPAN, launcher_x))

            x += vx / FPS
            if x < BALL_RADIUS or x > WIDTH - BALL_RADIUS:
                wall = BALL_RADIUS if x < BALL_RADIUS else WIDTH - BALL_RADIUS
                x, vx = 2 * wall - x, -vx
                bounces += 1
            t = frame / FPS
            y = LAUNCH_Y - SPEED * t + GRAVITY * t**2 / 2
            if frame > FLIGHT:
                snapshot("miss")
                if y >= HEIGHT + BALL_RADIUS:
                    break
                continue
            if (
                not hit
                and (x - tx) ** 2 + (y - ty) ** 2 <= (BALL_RADIUS + TARGET_RADIUS) ** 2
            ):
                score += 1
                bank_hits += bounces > before
                hit = True
            if frame == FLIGHT and abs(x - launcher_x) <= HALF_SPAN:
                catches += 1
            snapshot("flight")
            if catches == shots:
                break
        if catches < shots:
            break
    return Trial(
        catches == SHOTS and score >= SHOTS - 1,
        100 * score + 10 * catches + 3 * bank_hits,
        {
            "hits": score,
            "catches": catches,
            "shots": shots,
            "bank_hits": bank_hits,
            "bounces": bounces,
        },
    )


task = Task(
    "slingshot",
    "Hit at least six targets and catch all seven shots. Aim sets horizontal launch speed. "
    "Move the sling toward catch_x each frame. Bank shots earn a bonus.",
    ("x", "y", "vx", "vy", "launcher_x", "target_x", "target_y", "vertical_speed"),
    {
        "aim": Output("0.85 * (target_x - launcher_x)", -800, 800),
        "catch_x": Output("x", 0, WIDTH),
    },
    play,
    feedback=("hits", "catches", "bank_hits"),
)

# Mirror the target across the closer wall. Divide horizontal distance by the
# descending flight time to the target's height. Fold the catch point at both walls.
_DIRECT = "(target_x - launcher_x) * 900 / (840 + vertical_speed)"
_BANK = "(20 - target_x - launcher_x if target_x + launcher_x < 960 else 1900 - target_x - launcher_x)"
_INTERCEPT = "950 - abs((x - 10 + vx * (840 - vy) / 900) % 1880 - 940)"
CANDIDATES = {
    "direct": {"aim": _DIRECT, "catch_x": "launcher_x"},
    "direct_intercept": {"aim": _DIRECT, "catch_x": _INTERCEPT},
    "bank_estimate": {"aim": _BANK + " / 1.45", "catch_x": _INTERCEPT},
    "bank_track": {"aim": _BANK + " * 900 / (840 + vertical_speed)", "catch_x": "x"},
    "bank_intercept": {
        "aim": _BANK + " * 900 / (840 + vertical_speed)",
        "catch_x": _INTERCEPT,
    },
}
