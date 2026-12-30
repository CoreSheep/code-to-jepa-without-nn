"""Five-finger manipulation in MuJoCo."""

from ...policy import Output
from .._base import bind, simulation
from . import hand as pen


def build(entry, *, reactive=True):
    def rollout(scene, seed, act, save):
        # Reuse the published joint function whenever the policy keeps the launch speed.
        def targets(t):
            out = act(t=t)
            joints = (
                pen.joints if out["rate"] == pen.W else bind(pen.joints, W=out["rate"])
            )
            pose = joints(out["fingers_at"])
            if out["thumb_at"] != out["fingers_at"]:
                pose[-5:] = pen.thumb_joints(out["thumb_at"])
            return pose

        simulate = bind(pen.simulate, joints=targets)
        score = bind(pen.evaluate_spin, simulate=simulate)
        return score(scene, seed, save)

    return simulation(
        entry.name,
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
        scene=pen.Spin,
        rollout=rollout,
        quality=lambda end: -abs(end["pen_deg"] - 360) - 0.1 * end["peak_drift_mm"],
        feedback=(
            "pen_deg",
            "peak_drift_mm",
            "free_spin_deg",
            "thumb_support_fraction",
            "four_finger_hold_fraction",
        ),
    )
