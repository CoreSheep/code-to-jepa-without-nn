"""Non-learning controllers. Standard Gymnasium tasks and a paddle tracking study."""

import time

import mujoco as mj
import numpy as np
from scipy.linalg import expm, solve_discrete_are

GYM = {
    "pendulum": "InvertedPendulum-v5",
    "reacher": "Reacher-v5",
    "atari": "ALE/Breakout-v5",
}

# A separate 3-D instrument for ball and paddle telemetry, not used for Atari physics.
COURT = """<mujoco><worldbody><light pos="0 0 1"/>
<geom type="box" name="court" pos="0 0 -.012" size=".171 .148 .011" rgba=".045 .09 .15 1"/>
<body name="paddle" pos="0 -.108 .006">
<joint type="slide" axis="1 0 0"/>
<geom name="bat" type="box" size=".016 .004 .005" rgba=".1 .92 .7 1"/>
</body>
<body name="ball" pos="0 0 .006">
<joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
<geom name="signal" type="sphere" size=".0042" rgba="1 .45 .05 1"/>
</body></worldbody></mujoco>"""


class Control:
    def __init__(self, task, seed):
        import gymnasium as gym

        self.task = task
        if task == "atari":
            import ale_py

            gym.register_envs(ale_py)
            self.env = gym.make(GYM[task], frameskip=1)
            self.m = mj.MjModel.from_xml_string(COURT)
            self.d = mj.MjData(self.m)
        else:
            self.env = gym.make(GYM[task])
            self.m, self.d = self.env.unwrapped.model, self.env.unwrapped.data
        self.obs, self.info = self.env.reset(seed=seed)
        if task == "atari":
            self.d.qpos[:] = [0.053, 0, 0, -0.05]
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
    # All estimates below come from RGB pixels, without access to emulator RAM.
    o = e.obs
    total = 0.0
    last = None
    hits = 0
    direction = 0
    last_ball = None
    launch = True
    since_seen = 0
    lives = e.info["lives"]
    for k in range(1, 1801):
        red = (o[..., 0] > 172) & (o[..., 1] < 108)
        paddle = np.flatnonzero(red[191, 8:152]) + 8
        px = float(np.median(paddle)) if len(paddle) else 80.0
        yy, xx = np.nonzero(red[93:189, 8:152])
        ball = (float(xx.mean() + 8), float(yy.mean() + 93)) if len(xx) else None
        target = 80.0
        if ball:
            x, y = ball
            since_seen = 0
            target = x
            if last:
                dx, dy = x - last[0], y - last[1]
                if dy < 0 and direction > 0 and last[1] > 177:
                    hits += 1
                if dy:
                    direction = dy
                if dy > 0:
                    predict = x + dx * (186 - y) / dy
                    target = 79.5 + 70.5 - abs((predict - 9) % 282 - 141)
            last = ball
            last_ball = ball
        else:
            since_seen += 1
            last = None
        action = (
            1
            if launch or since_seen > 138
            else (2 if target - px > 3 else 3 if target - px < -3 else 0)
        )
        launch = False
        o, r, term, trunc, info = e.env.step(action)
        total += r
        if info["lives"] < lives:
            launch = True
            last_ball = None
            last = None
            direction = 0
        lives = info["lives"]
        bx, by = last_ball or (80.0, 93.0)
        visible = last_ball is not None and since_seen <= 2
        e.d.qpos[:] = [
            (px - 79.5) * 0.002,
            (bx - 79.5) * 0.002,
            (136 - by) * 0.002,
            0 if visible else -0.05,
        ]
        e.d.time = k / 60
        mj.mj_forward(e.m, e.d)
        if save:
            save(e.d, k)
        if term or trunc:
            break
    return {
        "score": total,
        "observed_returns": hits,
        "lives": int(lives),
        "steps": k,
        "frameskip": 1,
    }, hits >= 1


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
