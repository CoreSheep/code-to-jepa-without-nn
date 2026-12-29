"""A free pen rolls round a robotic thumb under two articulated fingers."""

import time
from math import acos, atan2, cos, hypot, pi, sin
from xml.etree import ElementTree as X

import mujoco as mj
import numpy as np

H = 0.196
R = 0.011
PAD = 0.007
PEN = 0.005
L1, L2 = 0.059, 0.052
ARM = 0.062
HALF = 0.011
HOME = R + PEN


def make_model():
    root = X.fromstring("""<mujoco model="Orbit / robotic hand">
      <compiler angle="radian" autolimits="true"/>
      <option timestep=".0005" integrator="implicitfast" cone="elliptic" impratio="10" iterations="40"/>
      <visual><global offwidth="1280" offheight="900"/><map znear=".005"/><quality shadowsize="2048"/></visual>
      <default><geom friction=".9 .001 .0001" solref=".002 1" solimp=".97 .998 .0002" condim="4"/>
      <joint damping=".004" armature=".00018"/></default>
      <worldbody><light pos=".2 .25 .6" dir="-.2 -.3 -1"/>
      <geom type="box" name="desk" pos="0 0 -.022" size=".6 .6 .022" rgba=".86 .79 .68 1"/>
      </worldbody><actuator/></mujoco>""")
    world = root.find("worldbody")
    white = ".82 .85 .88 1"
    ink = ".095 .125 .16 1"
    silver = ".49 .52 .54 1"
    orange = ".99 .22 .04 1"
    blue = ".035 .38 .88 1"

    def add(parent, tag, **kw):
        def fmt(x):
            return " ".join(map(str, x)) if isinstance(x, tuple) else str(x)

        return X.SubElement(parent, tag, {k: fmt(v) for k, v in kw.items()})

    def geom(body, shape, size, color, **kw):
        if kw.pop("decor", False):
            kw.update(contype=0, conaffinity=0, density=0)
        return add(body, "geom", type=shape, size=size, rgba=color, **kw)

    def rod(b, x, y, z, y2, r, color, **kw):
        return geom(b, "cylinder", r, color, fromto=(x, y, z, x, y2, z), **kw)

    palm = add(world, "body", name="palm", pos=(0, 0, H))
    geom(palm, "cylinder", (0.062, 0.008), ink, pos=(0, -0.106, -H + 0.008))
    geom(palm, "cylinder", (0.041, 0.076), silver, pos=(0, -0.106, -H + 0.092))
    geom(palm, "cylinder", (0.043, 0.008), ink, pos=(0, -0.106, -0.047))
    geom(palm, "box", (0.079, 0.024, 0.044), white, pos=(0, -0.105, 0))
    geom(palm, "box", (0.076, 0.003, 0.041), ink, pos=(0, -0.079, 0))
    rod(palm, 0, -0.08, 0, -0.016, 0.005, silver, decor=True)
    thumb = add(palm, "body", name="thumb")
    add(thumb, "joint", name="roll", axis=(0, -1, 0), damping=0.0003, armature=0.00005)
    add(root.find("actuator"), "position", name="roll", joint="roll", kp=4, kv=0.026)
    rod(thumb, 0, -0.016, 0, 0.014, R, ink, name="thumb_pad", mass=0.018)
    rod(thumb, 0, 0.014, 0, 0.015, 0.008, white, decor=True)
    rod(thumb, 0, 0.015, 0, 0.016, 0.004, orange, decor=True)
    for sign, label, y in [(-1, "index", -0.043), (1, "middle", 0.042)]:
        if sign < 0:
            rod(palm, -ARM, -0.078, 0, y - 0.009, 0.010, ink, decor=True)
        else:
            rod(palm, 0.114, -0.106, 0, y, 0.009, silver)
            for py in (-0.106, y):
                geom(
                    palm,
                    "capsule",
                    0.008,
                    white,
                    fromto=(ARM, py, 0, 0.114, py, 0),
                    decor=True,
                )
        parent = palm
        for i, length in enumerate((L1, L2)):
            name = label + str(i)
            link = add(
                parent,
                "body",
                name=name,
                pos=(sign * ARM, y, 0) if not i else (L1, 0, 0),
            )
            add(link, "joint", name=name, axis=(0, -1, 0))
            add(
                root.find("actuator"),
                "position",
                name=name,
                joint=name,
                kp=28,
                kv=0.095,
            )
            geom(
                link,
                "capsule",
                0.007,
                white,
                fromto=(0.003, 0, 0, length - 0.003, 0, 0),
                mass=0.021,
            )
            rod(link, 0, -0.009, 0, 0.009, 0.010, ink)
            rod(link, 0, 0.009, 0, 0.010, 0.007, silver, decor=True)
            rod(link, 0, 0.010, 0, 0.011, 0.003, ink, decor=True)
            parent = link
        rod(link, L2, 0, 0, -y + sign * 0.012, 0.0052, silver, mass=0.009)
        link = add(link, "body", name=label + "_roller", pos=(L2, -y, 0))
        add(link, "joint", axis=(0, -1, 0), damping=0.000005, armature=0.0000002)
        rod(link, 0, -0.012, 0, 0.012, PAD, ink, name=label + "_pad", mass=0.01)
        rod(link, 0, 0.012, 0, 0.013, 0.0057, white, decor=True)
        rod(link, 0, 0.013, 0, 0.014, 0.0026, blue, decor=True)
    pen = add(world, "body", name="pen", pos=(0, 0, H + HOME))
    add(pen, "freejoint")
    geom(
        pen,
        "cylinder",
        (PEN, 0.091),
        white,
        quat=(0.7071, 0, 0.7071, 0),
        name="barrel",
        mass=0.017,
    )
    for sign, color in [(-1, blue), (1, orange)]:
        for x, r, l, c in [
            (0.071, 0.00525, 0.020, color),
            (0.048, 0.00508, 0.0018, ink),
            (0.084, 0.0054, 0.0015, silver),
            (0.041, 0.00512, 0.0006, color),
            (0.037, 0.00512, 0.0006, color),
        ]:
            geom(
                pen,
                "cylinder",
                (r, l),
                c,
                pos=(sign * x, 0, 0),
                quat=(0.7071, 0, 0.7071, 0),
                decor=True,
            )
    return mj.MjModel.from_xml_string(X.tostring(root, encoding="unicode"))


def joints(angle, squeeze=0.00022):
    out = [angle]
    for s in (-1, 1):
        radius = R + 2 * PEN + PAD - squeeze
        x = s * HALF * cos(angle) - radius * sin(angle) - s * ARM
        z = s * HALF * sin(angle) + radius * cos(angle)
        elbow = s * acos(
            np.clip((x * x + z * z - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1, 1)
        )
        shoulder = atan2(z, x) - atan2(L2 * sin(elbow), L1 + L2 * cos(elbow))
        if s > 0 and shoulder < 0:
            shoulder += 2 * pi
        out.extend([shoulder, elbow])
    return np.array(out)


class Spin:
    task = "penspin"

    def __init__(self, task, seed):
        self.m = make_model()
        self.d = mj.MjData(self.m)
        self.reset(seed)

    def reset(self, seed):
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[[0, 1, 2, 4, 5]] = self.d.ctrl[:] = joints(0)
        self.d.joint(self.m.njnt - 1).qpos[0] += np.random.default_rng(seed).uniform(
            -0.001, 0.001
        )
        mj.mj_forward(self.m, self.d)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def evaluate_spin(e, seed, save=None, debug=False):
    m, d = e.m, e.d
    e.reset(seed)
    start = time.monotonic()
    t0 = 0.48
    period = 2.6
    logs = []
    for step in range(1, 201):
        t = step * 0.02
        f = np.clip((t - t0) / period, 0, 1)
        theta = 2 * pi * f - sin(2 * pi * f)
        lo = d.ctrl.copy()
        q = joints(theta)
        for k in range(1, 41):
            d.ctrl[:] = lo + (q - lo) * k / 40
            mj.mj_step(m, d)
        mj.mj_forward(m, d)
        if save is not None:
            save(d, step)
        p = d.body("pen")
        x, y, z = p.xpos
        r = hypot(z - H, x)
        pairs = [tuple(m.geom(i).name for i in c.geom) for c in d.contact]
        touching = any("barrel" in pair and "thumb_pad" in pair for pair in pairs)
        logs.append([atan2(-x, z - H), atan2(p.xmat[6], p.xmat[0]), r, y, touching])
        if debug and step % 10 == 0:
            print(
                step,
                round(theta, 2),
                np.round(logs[-1], 4),
                d.ncon,
                np.round(d.qpos[[0, 1, 2, 4, 5]] - q, 3),
                pairs[:6],
            )
    trace = np.array(logs)
    angles = np.degrees(np.unwrap(trace[:, :2], axis=0))
    delta = angles[-1] - angles[0]
    end = {
        "orbit_deg": round(float(delta[0]), 2),
        "pen_deg": round(float(delta[1]), 2),
        "thumb_contact": round(float(trace[:, 4].mean()), 3),
        "peak_drift_mm": round(float(np.max(abs(trace[:, 2] - HOME))) * 1000, 2),
    }
    ok = (
        np.all(abs(delta - 360) < 8)
        and end["thumb_contact"] > 0.82
        and end["peak_drift_mm"] < 4
        and not d.warning.number.any()
        and np.max(np.abs(trace[:, 3])) < 0.008
    )
    return {
        "task": e.task,
        "seed": seed,
        "pass_trial": bool(ok),
        "end": end,
        "duration_s": round(d.time, 2),
        "wall_s": round(time.monotonic() - start, 3),
    }, []


if __name__ == "__main__":
    print(evaluate_spin(Spin("penspin", 40100), 40100, debug=True)[0])
