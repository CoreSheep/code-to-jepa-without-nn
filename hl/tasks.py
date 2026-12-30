"""Trusted adapters. Reuse the published scorers without mutating their modules."""

from importlib import import_module
from types import FunctionType, SimpleNamespace

from .eval import Task, Trial
from .policy import Output


def _bind(fn, **dependencies):
    """Supply private bindings to the frozen functions that use module globals."""
    return FunctionType(
        fn.__code__,
        fn.__globals__ | dependencies,
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )


def _penspin():
    import penspin as pen

    def episode(act, seed):
        def targets(t):
            out = act(t=t)
            pose = _bind(pen.joints, W=out["rate"])(out["fingers_at"])
            if out["thumb_at"] != out["fingers_at"]:
                pose[-5:] = pen.thumb_joints(out["thumb_at"])
            return pose

        simulate = _bind(pen.simulate, joints=targets)
        score = _bind(pen.evaluate_spin, simulate=simulate)
        with pen.Spin("penspin", seed) as scene:
            row, _ = score(scene, seed)
        end = row["end"]
        cost = abs(end["pen_deg"] - 360) + 0.1 * end["peak_drift_mm"]
        return Trial(row["pass_trial"], -cost, end)

    return Task(
        "penspin",
        "Spin 360 degrees (+/-6), support with the thumb, then catch. Minimize "
        "absolute angle error + 0.1 * peak drift in mm. Input t is seconds. "
        "Called every 0.002 s for 1.5 s. rate controls the launch (0.350..0.384 s) "
        "in rad/s. fingers_at and thumb_at are continuously advancing playback clocks "
        "for the nominal joint trajectories. Both must track t throughout the motion, "
        "never fixed timestamps. Brake near t=0.855. Try a small timing correction "
        "of at most 0.001 s or adjust the rate by at most 0.01 rad/s.",
        ("t",),
        {
            "rate": Output(str(pen.W), 8, 20),
            "fingers_at": Output("t", 0, 1.6),
            "thumb_at": Output("t", 0, 1.6),
        },
        episode,
        feedback=(
            "pen_deg",
            "peak_drift_mm",
            "free_spin_deg",
            "thumb_support_fraction",
            "four_finger_hold_fraction",
        ),
    )


def _atari():
    import brick_policy as bricks
    import control

    def episode(act, seed):
        def choose(landing, slope, tiles, incoming, stale):
            planned = bricks.plan(landing, slope, tiles, incoming, stale)
            result = act(
                landing=float(landing),
                slope=float(slope),
                remaining=int(tiles.sum()),
                incoming=float(incoming),
                stale=int(stale),
                planned=int(planned),
            )
            return result["offset"]

        class Player(bricks.Player):
            aim = _bind(bricks.Player.aim, plan=choose)

        play = _bind(control.atari, Player=Player)
        with control.Control("atari", seed) as scene:
            end, passed = play(scene, None)
        end.pop("impacts")
        return Trial(passed, end["bricks_cleared"] - end["steps"] / 100_000, end)

    return Task(
        "atari",
        "Clear 108 bricks, then minimize frames. At each new RGB landing prediction "
        "set a paddle offset in pixels. Paddle target = landing - offset. planned "
        "is the ray-traced shot (+/-2), incoming is horizontal direction, stale "
        "counts returns without a hit. Try changing direction on repeated misses.",
        ("landing", "slope", "remaining", "incoming", "stale", "planned"),
        {"offset": Output("planned", -4, 4)},
        episode,
        feedback=(
            "bricks_remaining",
            "observed_returns",
            "planned_left_right",
            "steps",
            "lives",
        ),
    )


def _table(task):
    from lab import components, evaluate
    from titles import TASK_NAMES

    # lab initializes the pinned scene imports before these modules load.
    policy = import_module("policy")
    tracking = import_module("tracking")
    factory, score = components(task)
    width = 16 if task == "airpods" else 14
    names = tuple(f"u{i}" for i in range(width))

    def episode(act, seed):
        # Wrap only planner commands. The scorer retains its independent final holds.
        def corrected(step):
            def command(action):
                values = dict(zip(names, map(float, action), strict=True))
                result = act(t=float(scene.d.time), **values)
                step([result[k] for k in names])

            return command

        if task == "tracking":

            def reactive(look, step, home):
                tracking.run(look, corrected(step), home)

            scorer = _bind(tracking.evaluate_reactive, run=reactive)
        else:

            def plan(name, look, step):
                policy.run(name, look, corrected(step))

            scorer = _bind(evaluate, policy=SimpleNamespace(run=plan))
            if task == "airpods":
                scorer = _bind(score, evaluate=scorer)
        with factory(task, seed) as scene:
            row, _ = scorer(scene, seed)
        end = row["end"]
        if task in ("jepa", "tracking"):
            quality = -sum(end["error_mm"].values())
        elif task == "cube":
            quality = -abs(end["turn_deg"] - 90)
        elif task == "marker":
            quality = sum(end["in_cup"].values())
        else:
            quality = -end["socket_mm"]
        return Trial(row["pass_trial"], quality, end)

    layout = (
        "right then left, seven angles each, then two grippers"
        if width == 16
        else "left then right, six angles and one gripper per arm"
    )
    return Task(
        task,
        f"{TASK_NAMES[task]}. Refine the RGB planner's motor targets at 50 Hz. "
        f"Time t in seconds. Channels in radians and gripper meters, {layout}. "
        "Prefer small conditional corrections. Minimize final position or angle error.",
        ("t", *names),
        {k: Output(k, -8, 8) for k in names},
        episode,
        feedback=(
            "error_mm",
            "angle_deg",
            "turn_deg",
            "in_cup",
            "socket_mm",
            "lid_open_deg",
        ),
    )


def _gym(task):
    import control
    from titles import TASK_NAMES

    pendulum = task == "pendulum"
    inputs = tuple(f"x{i}" for i in range(4 if pendulum else 10))
    names = ("u0",) if pendulum else ("u0", "u1")
    limit = 3 if pendulum else 1

    def episode(act, seed):
        with control.Control(task, seed) as scene:
            base = control.stabilizer(scene.m) if pendulum else control.reach

            def command(obs):
                values = dict(
                    zip((*inputs, *names), map(float, (*obs, *base(obs))), strict=True)
                )
                target = act(**values)
                return [target[k] for k in names]

            score = _bind(
                control.evaluate_control, reach=command, stabilizer=lambda m: command
            )
            row, _ = score(scene, seed)
        return Trial(row["pass_trial"], row["end"]["reward"], row["end"])

    return Task(
        task,
        f"{TASK_NAMES[task]} in {control.GYM[task]}. Maximize return. "
        "x fields are the observation vector, u fields the original controller action.",
        (*inputs, *names),
        {k: Output(k, -limit, limit) for k in names},
        episode,
        feedback=("steps", "peak_angle_deg", "last_5_max_mm", "final_mm"),
    )


def load(name: str) -> Task:
    """Load a built-in or an explicitly named trusted local module:task."""
    if ":" in name:
        module, attr = name.split(":", 1)
        task = getattr(import_module(module), attr)
        if not isinstance(task, Task):
            raise TypeError("Expected a Task instance")
        return task
    if name == "penspin":
        return _penspin()
    if name == "atari":
        return _atari()
    if name in ("reacher", "pendulum"):
        return _gym(name)
    if name in ("jepa", "tracking", "cube", "airpods", "marker"):
        return _table(name)
    raise ValueError(f"Unknown task {name}. Use a built-in name or module:task")
