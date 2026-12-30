"""Balance a pole with a sign rule. Run with trinkle eval examples.cartpole:task."""

from trinkle import Output, Trial
from trinkle.adapters.gymnasium import Episode, gymnasium_task


def make_env():
    import gymnasium as gym

    return gym.make("CartPole-v1")


def score(episode: Episode) -> Trial:
    balanced = episode.truncated and not episode.terminated and episode.steps == 500
    return Trial(balanced, episode.total_reward, {"steps": episode.steps})


FIELDS = ("position", "velocity", "angle", "angular_velocity")

task = gymnasium_task(
    name="cartpole",
    goal="Balance for 500 steps. Push right for positive force, left otherwise.",
    inputs=FIELDS,
    outputs={
        "force": Output(
            "1 if angle + 0.2 * angular_velocity + 0.01 * position + 0.02 * velocity > 0 else -1",
            -1,
            1,
        )
    },
    make_env=make_env,
    observe=lambda state: dict(zip(FIELDS, state, strict=True)),
    action=lambda command: int(command["force"] > 0),
    score=score,
    max_steps=500,
    feedback=("steps",),
)
