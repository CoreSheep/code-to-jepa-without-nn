"""Non-learning controllers. Standard Gymnasium tasks and an RGB brick-breaking study."""

import time

import mujoco as mj
import numpy as np
from scipy.linalg import expm, solve_discrete_are

from .brick_policy import COLS, ROWS, Player, read_court

GYM = {
    "pendulum": "InvertedPendulum-v5",
    "reacher": "Reacher-v5",
    "atari": "ALE/Breakout-v5",
}

# The court is a telemetry display. ALE runs the game and resolves every collision.
TILES = slice(4, 4 + ROWS * COLS)
SPARK_ANGLES = (5, 37, 61, 110, 142, 169, 208, 260, 304, 332)
HIDDEN = -0.05
PALETTE = ("fb607c", "ff9464", "ffd15c", "47d6ad", "42b8ef", "7978ff")


def board_xy(x, y):
    return (x - 79.5) * 0.002, (111 - y) * 0.00136


def tile_xy(row, col):
    return board_xy(11.5 + 8 * col, 59.5 + 6 * row)


def court_xml():
    elements = [
        """<mujoco><default><geom contype="0" conaffinity="0"/></default>
    <worldbody><light pos="0 0 1"/>
    <geom type="box" name="court" pos="0 0 -.012" size=".171 .148 .011" rgba=".045 .09 .15 1"/>
    <body name="paddle" pos="0 -.10812 .006">
    <joint type="slide" axis="1 0 0"/>
    <geom name="bat" type="box" size=".012 .0031 .004" rgba=".1 .92 .7 1"/>
    </body>
    <body name="ball" pos="0 0 .006">
    <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
    <geom name="signal" type="sphere" size=".0036" rgba="1 .45 .05 1"/>
    </body>"""
    ]
    for row, color in enumerate(PALETTE):
        rgb = " ".join(str(channel / 255) for channel in bytes.fromhex(color))
        for col in range(COLS):
            x, y = tile_xy(row, col)
            elements.append(f"""<body name="tile_{row}_{col}" pos="{x} {y} .003">
                <joint type="slide" axis="0 0 1"/>
                <geom type="box" size=".00735 .00345 .0026" rgba="{rgb} 1"/></body>""")
    for i, angle in enumerate(SPARK_ANGLES):
        elements.append(f"""<body name="spark_{i}">
        <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
        <geom type="box" size="{0.0008 + 0.0005 * (i % 3)} .00055 .00055" euler="0 0 {angle}" rgba="1 .87 .55 1"/>
        </body>""")
    # The paddle shortens after the ball reaches the ceiling. Retract its ends.
    elements.append("""<body name="extensions">
        <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/>
        <geom type="box" pos="-.013 -.10812 .006" size=".003 .0031 .004" rgba=".58 1 .89 1"/>
        <geom type="box" pos=".013 -.10812 .006" size=".003 .0031 .004" rgba=".58 1 .89 1"/>
        </body>""")
    return "".join(elements) + "</worldbody></mujoco>"


def display_court(data, px, ball, tiles, frame, last_hit):
    q = data.qpos
    q[0] = board_xy(px, 191)[0]
    q[-2] = q[0]
    if ball is None:
        q[3] = HIDDEN
    else:
        q[1:3] = board_xy(*ball)
        q[3] = 0
    q[TILES] = np.where(tiles.ravel(), 0, HIDDEN)
    chips = q[TILES.stop : -2].reshape(len(SPARK_ANGLES), 3)
    chips[:, 2] = HIDDEN
    if last_hit is None:
        return
    age = frame - last_hit["frame"]
    if age < 20:
        x, y = tile_xy(last_hit["row"], last_hit["col"])
        for i, chip in enumerate(chips):
            t = age / (14 + i % 3 * 3)
            if t < 1:
                a = np.radians(SPARK_ANGLES[i])
                r = 0.003 + t * (0.012 + 0.006 * (i % 4))
                chip[:] = (
                    x + r * np.cos(a),
                    y + r * np.sin(a),
                    0.008 + 0.021 * t - 0.032 * t * t if age else HIDDEN,
                )


class Control:
    def __init__(self, task, seed, *, sticky=0.25):
        import gymnasium as gym

        self.task = task
        if task == "atari":
            import ale_py

            gym.register_envs(ale_py)
            self.env = gym.make(
                GYM[task], frameskip=1, repeat_action_probability=sticky
            )
            self.m = mj.MjModel.from_xml_string(court_xml())
            self.d = mj.MjData(self.m)
        else:
            self.env = gym.make(GYM[task])
            self.m, self.d = self.env.unwrapped.model, self.env.unwrapped.data
        self.obs, self.info = self.env.reset(seed=seed)
        if task == "atari":
            display_court(self.d, *read_court(self.obs), 0, None)
            mj.mj_forward(self.m, self.d)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.env.close()


def stabilizer(m):
    # Closed-form upright cart/pole equations, with the offset of the XML rod.
    cart, pole = m.body_mass[1:3]
    x, _, z = m.body_ipos[2]
    length = np.hypot(x, z)
    upright = -np.arctan2(x, z)
    ml = pole * length
    mass = np.array([[cart + pole, ml], [ml, m.body_inertia[2, 1] + ml * length]])
    forces = np.zeros((2, 5))
    forces[1, 1] = -ml * m.opt.gravity[2]
    forces[:, 2:4] = -np.diag(m.dof_damping)
    forces[0, 4] = m.actuator_gear[0, 0]
    dynamics = np.zeros((5, 5))
    dynamics[:2, 2:4] = np.eye(2)
    dynamics[2:4] = np.linalg.solve(mass, forces)
    step = expm(dynamics * (2 * m.opt.timestep))
    A, B = step[:4, :4], step[:4, 4:]
    Q = np.diag([2.0, 40.0, 1.0, 3.0])
    R = np.array([[0.3]])
    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return lambda obs: np.clip(-K @ (obs - [0, upright, 0, 0]), -3, 3)


def reach(obs):
    a, b = 0.1, 0.11
    x, y = obs[4:6]
    joint = np.arctan2(obs[2:4], obs[:2])
    elbow = np.arccos(np.clip((x * x + y * y - a * a - b * b) / (2 * a * b), -1, 1))
    elbow = min(elbow, 2.995)
    options = []
    for q in (elbow, -elbow):
        q0 = np.arctan2(y, x) - np.arctan2(b * np.sin(q), a + b * np.cos(q))
        err = np.array([q0, q]) - joint
        err[0] = (err[0] + np.pi) % (2 * np.pi) - np.pi
        options.append(err)
    diff = min(options, key=lambda e: np.dot(e, e))
    return np.clip(1.13 * diff - 0.135 * obs[6:8], -1, 1)


MAX_FRAMES = 54_000
WALL_SCORE = COLS * (7 + 7 + 4 + 4 + 1 + 1)


def atari(e, save, player=None):
    """The player sees RGB detections. Only the scorer receives rewards and lives."""
    if player is None:
        player = Player()
    px, ball, tiles = read_court(e.obs)
    if not tiles.all():
        raise ValueError("Expected a complete first wall at reset")
    total = 0.0
    broken = []
    restored = False
    last = None
    age = 4
    directed = [0, 0]
    for k in range(1, MAX_FRAMES + 1):
        returns = player.returns
        action = player.action(px, ball, tiles)
        if player.returns > returns and player.offset:
            directed[int(player.offset > 0)] += 1
        o, r, term, trunc, info = e.env.step(action)
        total += float(r)
        px, ball, current = read_court(o)
        if r or not np.array_equal(tiles, current):
            restored |= bool((current & ~tiles).any())
            for row, col in np.argwhere(tiles & ~current):
                broken.append({"frame": k, "row": int(row), "col": int(col)})
        tiles = current
        empty = not tiles.any()
        if save is not None or empty or term or trunc or k == MAX_FRAMES:
            if ball:
                last, age = ball, 0
            else:
                age += 1
            display_court(
                e.d,
                px,
                last if age <= 3 else None,
                tiles,
                k,
                broken[-1] if broken else None,
            )
            # Read width away from the border, where the paddle can be clipped.
            if 17 < px < 142 and ball and ball[1] < 180:
                e.d.qpos[-1] = HIDDEN if np.count_nonzero(o[191, 8:152, 0]) == 12 else 0
            e.d.time = k / 60
            mj.mj_forward(e.m, e.d)
            if save:
                save(e.d, k)
        if empty or term or trunc:
            break

    unique = len({(hit["row"], hit["col"]) for hit in broken})
    complete = (
        empty
        and unique == len(broken) == ROWS * COLS
        and not restored
        and total == WALL_SCORE
    )
    return {
        "score": total,
        "observed_returns": player.returns,
        "planned_left_right": directed,
        "bricks_cleared": unique,
        "bricks_remaining": int(tiles.sum()),
        "impacts": broken,
        "wall_restored": restored,
        "lives": int(info["lives"]),
        "steps": k,
        "frameskip": 1,
    }, bool(complete)


def evaluate_control(e, seed, save=None, *, controller=None):
    start = time.monotonic()
    task = e.task
    if task == "atari":
        result, ok = atari(e, save, controller)
    else:
        action = (
            controller
            if controller is not None
            else (stabilizer(e.m) if task == "pendulum" else reach)
        )
        o = e.obs
        total = 0
        peak = 0
        dist = []
        for k in range(1, e.env.spec.max_episode_steps + 1):
            o, r, term, trunc, _ = e.env.step(action(o))
            total += float(r)
            if task == "pendulum":
                peak = max(peak, abs(o[1]))
            else:
                dist.append(np.linalg.norm(o[-2:]) * 1000.0)
            if save:
                save(e.d, k)
            if term or trunc:
                break
        result = {"steps": k, "reward": round(total, 4)}
        if task == "pendulum":
            result.update(peak_angle_deg=round(float(np.degrees(peak)), 4))
            ok = k == 1000 and not term
        else:
            result.update(
                final_mm=round(float(dist[-1]), 3),
                last_5_max_mm=round(float(max(dist[-5:])), 3),
            )
            ok = max(dist[-5:]) <= 10.0
    return {
        "task": task,
        "env": GYM[task],
        "seed": seed,
        "pass_trial": bool(ok),
        "end": result,
        "duration_s": round(e.d.time, 4),
        "wall_s": round(time.monotonic() - start, 3),
    }, []
