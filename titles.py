"""One catalogue for CLI, reports, interactive playback and exported footage."""

TASK_NAMES = {
    "jepa": "Spell JEPA",
    "tracking": "Restore the Letter J",
    "cube": "Turn a Cube Layer",
    "marker": "Place Two Pens in a Cup",
    "airpods": "Dock the Earbud and Close the Case",
    "penspin": "Five-Finger Pen Spin",
    "atari": "Atari Brick Breaker",
    "pendulum": "Balance the Inverted Pendulum",
    "reacher": "Reach the Target",
}


def title(task):
    return f"{tuple(TASK_NAMES).index(task) + 1:02d}", TASK_NAMES[task]


def caption(task, speed):
    """The presentation receives only the task identity and playback speed."""
    number, name = title(task)
    return [number, name, f"Playback  {speed:g}×"]
