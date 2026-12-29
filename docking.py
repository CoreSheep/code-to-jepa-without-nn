"""A short-range magnetic seat and compliant charging contact for the right bud."""

import mujoco as mj
import numpy as np
from evaluate import Scene, evaluate


def limited(vector, limit):
    return vector * (limit / max(limit, np.linalg.norm(vector)))


class DockingScene(Scene):
    def __init__(self, task, seed=None):
        super().__init__(task, seed)
        self.bud = self.m.body("bud").id
        self.case = self.d.body("case")
        self.socket = self.d.site("socket")
        self.stem = self.d.site("stem")
        self.hand = np.array(
            [self.m.body(i).name.startswith("Arm_") for i in range(self.m.nbody)]
        )

    def pose_error(self):
        delta = self.case.xmat.reshape(3, 3).T @ (
            self.d.xpos[self.bud] - self.socket.xpos
        )
        angle = np.empty(3)
        mj.mju_subQuat(angle, self.case.xquat, self.d.xquat[self.bud])
        return delta, angle

    def seat_force(self):
        # The arm still has to insert and release the stem. No constraint or pose reset.
        d, b = self.d, self.bud
        delta, angle = self.pose_error()
        if not (
            -0.005 < delta[2] < 0.012
            and np.linalg.norm(delta[:2]) < 0.005
            and np.linalg.norm(angle) < 0.65
        ):
            return None
        rotation = self.case.xmat.reshape(3, 3)
        tip = rotation.T @ (self.stem.xpos - self.socket.xpos)
        if tip[2] > -0.010 or np.hypot(tip[0] + 0.003, tip[1]) > 0.004:
            return None
        if d.ncon:
            pairs = self.m.geom_bodyid[d.contact.geom]
            if np.any((pairs == b) & self.hand[pairs[:, ::-1]]):
                return None

        # cvel of this single free body is measured at its COM in world axes.
        omega, velocity = d.cvel[b, :3], d.cvel[b, 3:]
        displacement = d.xipos[b] - self.socket.xpos - rotation @ self.m.body_ipos[b]
        force = -170 * displacement - 1.65 * velocity
        # Spring-loaded floor, 0.1 mm travel under the weight of the earbud.
        force[2] = 440 * max(0, 0.0001 - delta[2]) - 0.65 * velocity[2]
        torque = 0.022 * (d.xmat[b].reshape(3, 3) @ angle) - 0.00012 * omega
        return np.r_[limited(force, 0.16), limited(torque, 0.0015)]

    def step(self, action=None, ms=20, disturb=True):
        if (
            not isinstance(ms, int)
            or ms <= 0
            or np.linalg.norm(self.d.xpos[self.bud] - self.socket.xpos) > 0.035
        ):
            return super().step(action, ms, disturb)
        applied = self.d.xfrc_applied[self.bud]
        previous = applied.copy()
        try:
            for _ in range(ms):
                wrench = self.seat_force()
                applied[:] = previous if wrench is None else previous + wrench
                super().step(action, 1)
                action = None
        finally:
            applied[:] = previous


def evaluate_docking(e, seed, save=None):
    # Require 200 ms of alignment while open, then keep checking through closure.
    stable = 0
    worst = np.zeros(3)
    limits = np.array([0.25, 0.25, 1.0])

    def inspect(data, step):
        nonlocal stable
        delta, angle = e.pose_error()
        errors = [
            1000 * np.linalg.norm(delta[:2]),
            1000 * abs(delta[2]),
            np.rad2deg(np.linalg.norm(angle)),
        ]
        if stable < 10:
            if data.joint("close").qpos[0] < 0.5 and np.all(errors < limits):
                stable += 1
            else:
                stable = 0
                worst.fill(0)
        if stable:
            np.maximum(worst, errors, out=worst)
        if save:
            save(data, step)

    result, frames = evaluate(e, seed, save=inspect)
    result["variant"] = "rgb_magnetic_seat"
    result["end"]["aligned_open"] = stable >= 10
    result["end"]["max_seated_error"] = (
        dict(zip(("lateral_mm", "height_mm", "rotation_deg"), worst.round(4).tolist()))
        if stable >= 10
        else None
    )
    result["pass_trial"] &= bool(stable >= 10 and np.all(worst < limits))
    return result, frames
