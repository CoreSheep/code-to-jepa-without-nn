"""Orchard. Sweep fruit around a central stone and harvest a 384."""

from itertools import pairwise
from random import Random

from trinkle import Output, Task, Trial

SIZE, TARGET, LIMIT = 5, 384, 160
STONE = SIZE * SIZE // 2
ROWS = tuple(tuple(range(i, i + SIZE)) for i in range(0, SIZE * SIZE, SIZE))
COLUMNS = tuple(zip(*ROWS, strict=True))
NEIGHBORS = tuple(
    (i, j) for line in ROWS + COLUMNS for i, j in pairwise(line) if STONE not in (i, j)
)


SNAKE = tuple(
    i for r, row in enumerate(ROWS) for i in (row[::-1] if r % 2 else row) if i != STONE
)


def _lanes(lines, reverse=False):
    """Split every line at the stone and traverse toward the swipe origin."""
    for line in lines:
        if reverse:
            line = line[::-1]
        if STONE in line:
            i = line.index(STONE)
            yield line[:i]
            yield line[i + 1 :]
        else:
            yield line


LANES = {
    "left": tuple(_lanes(ROWS)),
    "up": tuple(_lanes(COLUMNS)),
    "right": tuple(_lanes(ROWS, True)),
    "down": tuple(_lanes(COLUMNS, True)),
}


def slide(board, direction):
    """Return a flat board, harvest points and number of pairs before planting."""
    result = list(board)
    gain = merges = 0
    for lane in LANES[direction]:
        fruit = [board[i] for i in lane if board[i]]
        cursor = 0
        for position in lane:
            if cursor == len(fruit):
                result[position] = 0
                continue
            value = fruit[cursor]
            cursor += 1
            if cursor < len(fruit) and fruit[cursor] == value:
                cursor += 1
                value *= 2
                merges += 1
                gain += value
            result[position] = value
    return tuple(result), gain, merges


def _plant(board, rng, merges=0):
    spot = rng.choice([i for i, value in enumerate(board) if value == 0])
    # Multiple pairs in one swipe guarantee a 6.
    fruit = 6 if rng.random() < 0.2 or merges >= 2 else 3
    return board[:spot] + (fruit,) + board[spot + 1 :], divmod(spot, SIZE)


def _start(rng):
    board = (0,) * STONE + (-1,) + (0,) * STONE
    for _ in range(4):
        board, _ = _plant(board, rng)
    return board


def _features(board, gain, merges):
    pairs = ready = rough = 0
    for i, j in NEIGHBORS:
        x, y = board[i], board[j]
        if x and y:
            if x == y:
                pairs += 1
                ready += x
            rough += abs(x.bit_length() - y.bit_length())
    return {
        "gain": gain,
        "merges": merges,
        "space": board.count(0),
        "pairs": pairs,
        "rough": rough,
        "corner": max(board[0], board[4], board[20], board[24]),
        "order": sum((len(SNAKE) - i) * board[k] for i, k in enumerate(SNAKE)),
        "ready": ready,
    }


def play(act, seed, record=None) -> Trial:
    """Rank legal slides using visible information, then sample the new fruit."""
    rng = Random(seed)
    board = _start(rng)
    score = move = 0
    direction, spawn = "", None
    while True:
        peak = max(board)
        if record is not None:
            record(
                {
                    "board": tuple(
                        board[i : i + SIZE] for i in range(0, len(board), SIZE)
                    ),
                    "score": score,
                    "move": move,
                    "peak": peak,
                    "direction": direction,
                    "spawn": spawn,
                }
            )
        if peak >= TARGET or move == LIMIT:
            break
        options = []
        for swipe in LANES:
            after, gain, merges = slide(board, swipe)
            if after != board:
                priority = act(**_features(after, gain, merges))["priority"]
                options.append((priority, swipe, after, gain, merges))
        if not options:
            break
        _, direction, after, gain, merges = max(options, key=lambda x: x[0])
        score += gain
        move += 1
        board, spawn = _plant(after, rng, merges)
    return Trial(peak >= TARGET, score, {"peak": peak, "moves": move})


def opening(seed):
    return _start(Random(seed))


task = Task(
    "orchard",
    "Reach a 384 fruit within 160 swipes. Maximize total merge points. "
    "Highest priority wins among legal swipes, before planting. Two merges guarantee a new 6. "
    "gain is merge points, space counts empty cells and pairs is the number of adjacent matches. "
    "ready sums one fruit value per match, rough sums "
    "adjacent rank gaps, corner is the largest corner fruit and order favors large fruit "
    "early on a snake path from the top left.",
    ("gain", "merges", "space", "pairs", "rough", "corner", "order", "ready"),
    {"priority": Output("gain", -1e9, 1e9)},
    play,
    feedback=("peak", "moves"),
    case_group=opening,
)

CANDIDATES = {
    "space": {"priority": "space * 30 + gain + pairs * 5"},
    "pairing": {"priority": "space * 15 + pairs * 12 - rough + gain"},
    "corner": {"priority": "corner * 3 + space * 12 + pairs * 8 + gain - rough * 2"},
    "snake": {"priority": "order + 3 * gain + 60 * space + 40 * pairs"},
    "smooth": {
        "priority": "order + 4 * gain + 60 * space + 40 * pairs - 15 * rough + 5 * corner"
    },
    # Break close decisions in favor of neighboring fruits with similar ranks.
    "smooth_space": {"priority": "space * 30 + gain + pairs * 5 - rough / 100"},
    # Prioritize large pairs over the same number of small pairs.
    "ripe_pairs": {"priority": "space * 15 + gain + pairs * 5 + ready - rough / 100"},
    "clusters": {"priority": "space * 15 + gain + pairs * 18 + ready - rough"},
}
