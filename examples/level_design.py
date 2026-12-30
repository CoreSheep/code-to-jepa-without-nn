"""Design a tutorial level by placing a single bridge between two cliffs."""

import json
from collections import deque
from random import Random
from typing import NamedTuple

from trinkle import Output, Task, Trial

HEIGHT = 15
CENTER = HEIGHT // 2


class Terrain(NamedTuple):
    start: int
    exit_row: int
    left_lo: int
    left_hi: int
    right_lo: int
    right_hi: int


def layout(seed):
    """Both banks have at least one common landing. Hide the generating row."""
    rng = Random(seed)
    pivot = rng.randrange(HEIGHT)

    def bank():
        return rng.randint(0, pivot), rng.randint(pivot, HEIGHT - 1)

    return Terrain(rng.randrange(HEIGHT), rng.randrange(HEIGHT), *bank(), *bank())


def board(terrain: Terrain, bridge: int):
    """The outer lanes connect vertically. Only the bridge crosses the gap."""
    return tuple(
        ("S" if row == terrain.start else ".")
        + ("." if terrain.left_lo <= row <= terrain.left_hi else "#")
        + ("=" if row == bridge else "#")
        + ("." if terrain.right_lo <= row <= terrain.right_hi else "#")
        + ("E" if row == terrain.exit_row else ".")
        for row in range(HEIGHT)
    )


def shortest_path(grid):
    """Verify the actual tiles independently of the placement heuristic."""
    start = next((y, row.index("S")) for y, row in enumerate(grid) if "S" in row)
    seen = {start}
    queue = deque([(start, 0)])
    while queue:
        (y, x), steps = queue.popleft()
        if grid[y][x] == "E":
            return steps
        for r, c in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if not (0 <= r < len(grid) and 0 <= c < len(grid[r])):
                continue
            if grid[r][c] != "#" and (r, c) not in seen:
                seen.add((r, c))
                queue.append(((r, c), steps + 1))
    return None


def design(act, seed):
    terrain = layout(seed)
    row = round(act(**terrain._asdict())["bridge"])
    steps = shortest_path(board(terrain, row))
    # A shortest path cannot use more steps than there are tiles.
    cost = steps if steps is not None else HEIGHT * 5
    return Trial(steps is not None, -cost, {"steps": steps, "bridge": row})


task = Task(
    "level_design",
    "Place a bridge at an integer row inside both banks' inclusive ranges. "
    "Make the exit reachable, then minimize the shortest route from start to exit.",
    Terrain._fields,
    {"bridge": Output(str(CENTER), 0, HEIGHT - 1)},
    design,
    feedback=("steps",),
    case_group=layout,
)


def coach(prompt):
    """First repair disconnected maps, then shorten the route on playable ones."""
    feedback = json.loads(prompt.split("\n", 1)[1])["feedback"]
    target = (
        str(CENTER)
        if feedback["passes"] < feedback["total"]
        else "(start + exit_row) / 2"
    )
    rule = f"max(max(left_lo, right_lo), min(min(left_hi, right_hi), {target}))"
    return json.dumps({"bridge": rule})
