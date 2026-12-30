"""Five-finger pen spin. Dimensions in metres, angles in radians."""

import time
from math import acos, atan2, cos, hypot, sin
from xml.etree import ElementTree as X

import mujoco as mj
import numpy as np

H = 0.193
NAMES = ("index", "middle", "ring", "little")
# Base of each metacarpophalangeal joint, phalanx lengths through pad centre
FINGERS = dict(
    zip(
        NAMES,
        [
            ((-0.030, 0.025, 0.119), (0.041, 0.025, 0.018)),
            ((-0.009, 0.027, 0.121), (0.045, 0.027, 0.019)),
            ((0.012, 0.025, 0.117), (0.043, 0.026, 0.018)),
            ((0.034, 0.019, 0.116), (0.038, 0.024, 0.018)),
        ],
    )
)
PAD = 0.0074
PEN = 0.0047
THUMB = 0.010
# thumb neutral orientation from base to tip
TL = (0.044, 0.034, 0.025)
TQ = (1.84, 1.1, 0.0, -0.94, -0.16)


def thumb_origin():
    dx = dy = dz = 0
    yaw, tilt, _twist, mcp, ip = TQ
    for a, l in zip([tilt, tilt + mcp, tilt + mcp + ip], TL):
        dx += l * sin(a) * sin(yaw)
        dy -= l * sin(a) * cos(yaw)
        dz += l * cos(a)
    return (-dx, -dy, H - 0.0057 - THUMB - dz)


def make_model():
    root = X.fromstring("""<mujoco model="Five / pen">
    <compiler angle="radian" autolimits="true"/>
    <option timestep=".00025" integrator="implicitfast" cone="elliptic" impratio="10" iterations="40"/>
    <visual><global offwidth="1280" offheight="900"/><map znear=".005"/><quality shadowsize="2048"/></visual>
    <default><geom friction=".25 .0002 .00001" solref=".001 1" solimp=".97 .998 .0002" condim="4"/>
    <joint damping=".004" armature=".00003"/></default>
    <worldbody><light pos=".2 .25 .6" dir="-.2 -.3 -1"/>
    <geom type="box" name="desk" pos="0 0 -.022" size=".6 .6 .022" rgba=".86 .79 .68 1"/>
    </worldbody><actuator/></mujoco>""")
    world = root.find("worldbody")
    white = ".85 .86 .89 1"
    ink = ".12 .148 .18 1"

    def add(parent, tag, **kw):
        def fmt(x):
            return " ".join(map(str, x)) if isinstance(x, tuple) else str(x)

        return X.SubElement(parent, tag, {k: fmt(v) for k, v in kw.items()})

    def geom(body, shape, size, color=white, **kw):
        return add(body, "geom", type=shape, size=size, rgba=color, **kw)

    def hinge(body, name, axis, limits):
        add(body, "joint", name=name, axis=axis, range=limits)
        add(
            root.find("actuator"),
            "position",
            name=name,
            joint=name,
            kp=98,
            kv=0.135,
            forcerange=(-3, 3),
        )

    palm = add(world, "body", name="palm")
    geom(palm, "box", (0.041, 0.012, 0.029), pos=(0, 0.025, 0.074))
    geom(palm, "cylinder", (0.033, 0.021), ink, pos=(0, 0.025, 0.021))
    # Fixed knuckle sockets and a thenar support for the thumb base.
    for center, _ in FINGERS.values():
        geom(
            palm,
            "capsule",
            0.007,
            fromto=(center[0], 0.025, 0.098, *center),
            contype=0,
            conaffinity=0,
        )
    geom(
        palm,
        "capsule",
        0.012,
        fromto=(-0.027, 0.023, 0.069, *thumb_origin()),
        contype=0,
        conaffinity=0,
    )
    for finger in (*NAMES, "thumb"):
        is_thumb = finger == "thumb"
        base, lengths = (thumb_origin(), TL) if is_thumb else FINGERS[finger]
        parent = palm
        for i, length in enumerate(lengths):
            name = finger + str(i)
            link = add(
                parent, "body", name=name, pos=base if not i else (0, 0, lengths[i - 1])
            )
            if i == 0:
                if is_thumb:
                    hinge(link, "opposition", (0, 0, 1), (-2.2, 2.2))
                else:
                    hinge(link, finger + "_spread", (0, 1, 0), (-0.42, 0.42))
            hinge(
                link,
                name,
                (1, 0, 0),
                (-1.5, 1.8) if is_thumb else ((-0.85, 1.68) if i == 0 else (0, 2.1)),
            )
            if i == 0 and is_thumb:
                hinge(link, "pronation", (0, 0, 1), (-1.2, 1.2))
            geom(
                link,
                "capsule",
                0.005 if not is_thumb else 0.008,
                fromto=(0, 0, 0, 0, 0, length - (0.014 if i == 2 else 0.003)),
                mass=0.014,
            )
            if i == 2:
                if not is_thumb:
                    geom(
                        link,
                        "sphere",
                        PAD,
                        ink,
                        name=finger + "_pad",
                        pos=(0, 0, length),
                        mass=0.005,
                        friction=".013 .00001 .00001",
                        priority=2,
                    )
                else:
                    geom(
                        link,
                        "box",
                        (0.009, 0.009, 0.003),
                        ink,
                        pos=(0, 0, length + 0.007),
                        name="thumb_pad",
                        mass=0.008,
                        priority=2,
                        friction=".11 .0001 .00001",
                    )
            parent = link
    pen = add(world, "body", name="pen", pos=(0, 0, H))
    add(pen, "freejoint", name="pen_free")
    geom(
        pen,
        "capsule",
        PEN,
        fromto=(-0.087, 0, 0, 0.087, 0, 0),
        name="barrel",
        mass=0.009,
    )
    for s, col in [(-1, ".05 .31 .74 1"), (1, ".95 .28 .04 1")]:
        geom(
            pen,
            "sphere",
            0.0057,
            ink,
            pos=(s * 0.005, 0, 0),
            name="grip" + str(s),
            mass=0.0005,
        )
        geom(
            pen,
            "cylinder",
            (0.0052, 0.011),
            col,
            pos=(s * 0.08, 0, 0),
            quat=(0.7071, 0, 0.7071, 0),
            mass=0.004,
        )
    return mj.MjModel.from_xml_string(X.tostring(root, encoding="unicode"))


def ik(finger, x, y, z):
    (bx, by, bz), (a, b, c) = FINGERS[finger]
    dx = x - bx
    dz = z - bz
    dp = by - y
    spread = atan2(dx, dz)
    h = hypot(dx, dz)
    d2 = h * h + dp * dp
    # Coupled distal flexion. Solve the monotone reach equation by bisection.
    lo, hi = 0.0, 1.98
    for i in range(18):
        t = (lo + hi) * 0.5
        r = (
            a * a
            + b * b
            + c * c
            + 2 * (a * b * cos(t) + b * c * cos(0.62 * t) + a * c * cos(1.62 * t))
        )
        if r > d2:
            lo = t
        else:
            hi = t
    flex = atan2(dp, h) - atan2(
        b * sin(t) + c * sin(1.62 * t), a + b * cos(t) + c * cos(1.62 * t)
    )
    return [spread, flex, t, 0.62 * t]


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


LEVER = 0.025
W = 14.0
LAUNCH = 0.034
START = 0.35


def brace(t):
    # Lift the pen, then settle it into the two launch fingers.
    return 0.0039 * (ease((t - 0.015) / 0.16) - ease((t - 0.175) / 0.165))


def thumb_joints(t):
    # Two-link reach with the IP joint counter-rotating to keep the pad level.
    arc = ease((t - 0.40) / 0.17) - ease((t - 0.57) / 0.20)
    turn = ease((t - 0.40) / 0.38)
    x, y, z = thumb_origin()
    dx = -x - 0.0007 * arc
    dy = -y + 0.0016 * turn
    dz = H - 0.0057 - THUMB - z - TL[2] + brace(t) + 0.0039 * arc
    reach = hypot(dx, dy)
    a, b, _ = TL
    mcp = -acos((reach * reach + dz * dz - a * a - b * b) / (2 * a * b))
    tilt = atan2(reach, dz) - atan2(b * sin(mcp), a + b * cos(mcp))
    thumb = (atan2(dx, -dy), tilt, 0, mcp, -tilt - mcp)
    f = ease((t - 0.94) / 0.43)
    end = (1.03, 1.42, 0.26, -1.34, -0.88)
    return [a + (b - a) * f for a, b in zip(thumb, end)]


def joints(t):
    out = []
    dt = t - START
    u = min(LAUNCH, max(0.0, dt))
    # Opposite tangential pushes on either side of the balance point.
    angle = 0.5 * W / LAUNCH * u * u
    leave = ease((dt - LAUNCH) / 0.060)
    # A gentle stop with the two outside fingers, then an alternating
    # four-finger hold. Catch locations include the thumb's lateral motion.
    brake = -0.315 * max(0.0, min(1.35, (0.855 - t) / 0.052)) ** 2
    held_height = H + 0.00085 * ease((t - 0.86) / 0.056)
    for finger, s in [("index", -1), ("middle", 0), ("ring", 1), ("little", 0)]:
        if s:
            x = s * (cos(angle) * LEVER + sin(angle) * (PAD + PEN))
            y = s * (sin(angle) * LEVER - cos(angle) * (PAD + PEN))
            z = H - 0.032 * leave
            x -= 0.005 * leave
            y -= (0.009 if s > 0 else 0.002) * leave
            catch = ease((t - 0.665) / 0.113) if s < 0 else 0
            a = brake
            x += (s * (cos(a) * LEVER - sin(a) * (PAD + PEN)) - x) * catch
            y += (0.0025 + s * (sin(a) * LEVER + cos(a) * (PAD + PEN)) - y) * catch
            z += (held_height - z) * catch
        elif finger == "middle":
            x, y, z = -0.007, 0.019, H - 0.007 - 0.026 * ease((t - 0.05) / 0.25)
        else:
            x, y, z = 0.039, 0.007, H - 0.016 - 0.024 * ease((t - 0.09) / 0.32)
        if finger == "little":
            f = ease((t - 0.68) / 0.122)
            a = brake
            x += f * (0.036 * cos(a) - 0.0121 * sin(a) - x)
            y += f * (0.0025 + 0.036 * sin(a) + 0.0121 * cos(a) - y)
            z += f * (held_height - z)
        elif finger in ("middle", "ring"):
            f = ease((t - 0.755) / 0.135)
            x += f * ((-0.012 if finger == "middle" else 0.017) - x)
            y += f * (0.0025 + (0.01203 if finger == "middle" else -0.01203) - y)
            z += f * (held_height - z)
        if finger == "ring":
            y -= 0.36 * brace(t)
            z -= 0.85 * brace(t)
        out += ik(finger, x, y, z + brace(t))
    return np.array([*out, *thumb_joints(t)])


class Spin:
    task = "penspin"

    def __init__(self, task, seed):
        self.m = make_model()
        self.d = mj.MjData(self.m)
        self.reset(seed)

    def reset(self, seed):
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[:-7] = self.d.ctrl[:] = joints(0)
        self.offset = float(np.random.default_rng(seed).uniform(-0.001, 0.001))
        self.d.joint("pen_free").qpos[0] += self.offset
        mj.mj_forward(self.m, self.d)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def simulate(e, dur=1.5, save=None):
    m, d = e.m, e.d
    for k in range(1, round(dur * 500) + 1):
        q = joints(k * 0.002)
        begin = d.ctrl.copy()
        for i in range(1, 9):
            d.ctrl[:] = begin + (q - begin) * (i / 8)
            mj.mj_step(m, d)
        mj.mj_forward(m, d)
        if save is not None:
            save(d, k)
        yield k, d


def evaluate_spin(e, seed, save=None):
    """Observe contacts and pen orientation only for scoring, never for driving the pen."""
    start = time.monotonic()
    e.reset(seed)
    trace = []
    thumb_motion = []
    pen = e.m.body("pen").id
    names = (*NAMES, "thumb")
    owners = [
        next((name for name in names if e.m.body(b).name.startswith(name)), None)
        for b in e.m.geom_bodyid
    ]
    contacts = []
    valid = True
    for _, d in simulate(e, save=save):
        if 0.40 <= d.time <= 0.78:
            thumb_motion.append(
                [d.geom("thumb_pad").xpos[2], d.joint("thumb1").qpos[0]]
            )
        hit = set()
        for i, j in d.contact.geom:
            if e.m.geom_bodyid[i] == pen:
                hit.add(owners[j])
            if e.m.geom_bodyid[j] == pen:
                hit.add(owners[i])
        contacts.append([name in hit for name in names])
        p = d.body("pen")
        x, y, z = p.xpos
        trace.append([atan2(p.xmat[3], p.xmat[0]), x, y, z, p.xmat[6]])
        q = d.qpos[:-7]
        limits = e.m.jnt_range[:-1]
        valid &= bool(
            (q >= limits[:, 0] - 0.001).all()
            and (q <= limits[:, 1] + 0.001).all()
            and None not in hit
        )
    data = np.array(trace)
    contact = np.array(contacts)
    yaw = np.degrees(np.unwrap(data[:, 0]))
    delta = float(yaw[-1] - yaw[0])
    peak = float(np.max(np.linalg.norm(data[:, 1:4] - [0, 0, H], axis=1)) * 1000)
    # Check release and recovery separately. Never count co-rotation in a
    # closed grip, a full turn followed by a drop, or a motionless pinch.
    coast = slice(215, 370)  # 430–740 ms
    recovered = slice(-100, None)  # final 200 ms
    grip = contact[recovered, :4].all(axis=1).mean()
    counters = dict(zip(names, contact.sum(axis=0).tolist()))
    supported = contact[coast, 4].mean()
    released = not contact[coast, :4].any() and yaw[369] - yaw[215] > 180
    steady = np.ptp(yaw[recovered]) < 2 and np.linalg.norm(d.qvel[-6:-3]) < 0.006
    ok = (
        valid
        and abs(delta - 360) < 6
        and min(counters.values()) > 0
        and released
        and supported > 0.10
        and grip > 0.9
        and steady
        and peak < 7
        and np.max(np.abs(data[:, 4])) < 0.12
        and not d.warning.number.any()
        and np.isfinite(d.qpos).all()
    )
    lift, flex = np.ptp(thumb_motion, axis=0)
    end = {
        "thumb_lift_mm": round(float(lift * 1000), 3),
        "thumb_mcp_deg": round(float(np.degrees(flex)), 3),
        "pen_deg": round(delta, 2),
        "peak_drift_mm": round(peak, 3),
        "contact_samples": counters,
        "free_spin_deg": round(float(yaw[369] - yaw[215]), 2),
        "thumb_support_fraction": round(float(supported), 3),
        "four_finger_hold_fraction": round(float(grip), 3),
        "within_joint_limits_and_clear": valid,
    }
    return {
        "task": e.task,
        "seed": seed,
        "pass_trial": bool(ok),
        "initial_offset_mm": e.offset * 1000,
        "end": end,
        "duration_s": round(d.time, 4),
        "wall_s": round(time.monotonic() - start, 3),
    }, []
