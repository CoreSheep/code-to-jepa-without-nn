"""Non-learning controllers. Standard Gymnasium tasks and an RGB brick-breaking study."""

import time
from collections import deque

import mujoco as mj
import numpy as np
from scipy.linalg import expm, solve_discrete_are

GYM = {
    "pendulum": "InvertedPendulum-v5",
    "reacher": "Reacher-v5",
    "atari": "ALE/Breakout-v5",
}

# The court is a telemetry display. ALE runs the game and resolves every collision.
ROWS, COLS = 6, 18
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
    <geom name="bat" type="box" size=".016 .0031 .004" rgba=".1 .92 .7 1"/>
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
    return "".join(elements) + "</worldbody></mujoco>"


def read_court(rgb):
    # A full cell spans 8 by 6 pixels. A passing ball covers at most eight.
    play = rgb[32:189, 8:152]
    cells = play[25:61, :, 0].reshape(ROWS, 6, COLS, 8)
    tiles = np.count_nonzero(cells, axis=(1, 3)) > 24
    # In the wall the ball takes on the color of each scanline, including in
    # empty slots. Subtract the occupied area instead of looking for a red ball.
    moving = play[..., 0] != 0
    moving[25:61] &= ~tiles.repeat(6, axis=0).repeat(8, axis=1)
    yy, xx = np.nonzero(moving)
    ball = (float(xx.mean() + 8), float(yy.mean() + 32)) if len(xx) else None
    bat = np.flatnonzero(rgb[191, 8:152, 0] > 172)
    px = float(bat.mean() + 8) if len(bat) else 79.5
    return px, ball, tiles


def display_court(data, px, ball, tiles, frame, last_hit):
    q = data.qpos
    q[0] = board_xy(px, 191)[0]
    if ball is None:
        q[3] = HIDDEN
    else:
        q[1:3] = board_xy(*ball)
        q[3] = 0
    q[TILES] = np.where(tiles.ravel(), 0, HIDDEN)
    chips = q[TILES.stop :].reshape(len(SPARK_ANGLES), 3)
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
    def __init__(self, task, seed):
        import gymnasium as gym

        self.task = task
        if task == "atari":
            import ale_py

            gym.register_envs(ale_py)
            self.env = gym.make(GYM[task], frameskip=1)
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


def atari(e, save):
    px, ball, tiles = read_court(e.obs)
    total = 0.0
    returns = 0
    flight = deque(maxlen=6)
    direction = 0
    last = None
    launch = True
    since_seen = 0
    lives = e.info["lives"]
    broken = []
    for k in range(1, 1801):
        target = 80.0
        if ball:
            x, y = ball
            since_seen = 0
            target = x
            if last:
                dx, dy = x - last[0], y - last[1]
                if dy < 0 and direction > 0 and last[1] > 177:
                    returns += 1
                if dy * direction < 0:
                    flight.clear()
                if dy:
                    direction = dy
                if dy > 0:
                    # Estimate slope across several pixels to avoid reacting to raster jitter.
                    if flight and dx * (x - flight[0][0]) < 0:
                        flight.clear()
                    x0, y0 = flight[0] if flight else last
                    predict = x + (x - x0) * (187 - y) / (y - y0)
                    target = 150 - abs((predict - 9) % 282 - 141)
            flight.append(ball)
            last = ball
        else:
            since_seen += 1
            flight.clear()
            if since_seen >= 3:
                last = None
                direction = 0
        action = (
            1
            if launch or since_seen > 138
            else (2 if target - px > 3 else 3 if target - px < -3 else 0)
        )
        o, r, term, trunc, info = e.env.step(action)
        total += r
        launch = info["lives"] < lives
        if launch:
            flight.clear()
            last = None
            direction = 0
        lives = info["lives"]
        # The ball, gaps and paddle must all describe the same emulated frame.
        px, ball, current = read_court(o)
        for row, col in np.argwhere(tiles & ~current):
            broken.append({"frame": k, "row": int(row), "col": int(col)})
        tiles = current
        # ALE can fully occlude the sprite behind the wall, edge or paddle
        # for 1–3 frames. Hold the last observation through that short gap.
        display_court(e.d, px, ball or last, tiles, k, broken[-1] if broken else None)
        e.d.time = k / 60
        mj.mj_forward(e.m, e.d)
        if save:
            save(e.d, k)
        if term or trunc:
            break
    return {
        "score": total,
        "observed_returns": returns,
        "bricks_cleared": len(broken),
        "bricks_remaining": int(tiles.sum()),
        "impacts": broken,
        "lives": int(lives),
        "steps": k,
        "frameskip": 1,
    }, returns >= 1 and bool(broken)


def evaluate_control(e, seed, save=None):
    start = time.monotonic()
    task = e.task
    if task == "atari":
        result, ok = atari(e, save)
    else:
        action = stabilizer(e.m) if task == "pendulum" else reach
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
