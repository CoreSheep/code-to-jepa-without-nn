"""Mosaic. Complete colorful rows using a shuffled set of six ceramic motifs."""

from itertools import islice, pairwise
from random import Random

from trinkle import Output, Task, Trial

WIDTH, HEIGHT, DROPS = 8, 14, 60
TARGET = 22
EMPTY = (0,) * WIDTH
MOTIFS = (
    ("##",),
    ("###",),
    ("#.", "##"),
    ("#.#", "###"),
    ("##", "##", "#."),
    ("#..", "##.", ".##"),
)


def _placements(motif):
    """Enumerate distinct rotations and horizontal offsets in stable tie order."""
    cells = tuple(
        (x, y)
        for y, row in enumerate(motif)
        for x, tile in enumerate(row)
        if tile == "#"
    )
    seen = set()
    for _ in range(4):
        cells = tuple(sorted(cells))
        if cells in seen:
            break
        seen.add(cells)
        right = max(x for x, _ in cells)
        for offset in range(WIDTH - right):
            yield tuple((x + offset, y) for x, y in cells)
        cells = tuple((y, right - x) for x, y in cells)


PLACEMENTS = tuple(tuple(_placements(motif)) for motif in MOTIFS)


def _heights(board):
    return tuple(
        next((HEIGHT - y for y, tile in enumerate(col) if tile), 0)
        for col in zip(*board, strict=True)
    )


def _wells(profile):
    """Sum squared depths of exposed one-column gaps, including wall edges."""
    sides = (HEIGHT,) + profile + (HEIGHT,)
    return sum(
        max(0, min(sides[i], sides[i + 2]) - height) ** 2
        for i, height in enumerate(profile)
    )


def _place(board, piece, color):
    """Paint the final cells, tally palette bonuses and remove full rows together."""
    rows = list(board)
    for x, y in piece:
        rows[y] = rows[y][:x] + (color,) + rows[y][x + 1 :]
    cleared = tuple(y for y, row in enumerate(rows) if 0 not in row)
    points = sum(100 + 10 * len(set(rows[y])) for y in cleared)
    if cleared:
        points += 25 * (len(cleared) - 1)
        rows = [EMPTY] * len(cleared) + [row for row in rows if 0 in row]
    return tuple(rows), cleared, points


def _choose(act, board, color):
    heights = _heights(board)
    best = None
    for shape in PLACEMENTS[color - 1]:
        drop = min(HEIGHT - heights[x] - y - 1 for x, y in shape)
        if drop < 0:
            continue
        piece = tuple((x, y + drop) for x, y in shape)
        after, cleared, points = _place(board, piece, color)
        profile = _heights(after)
        filled = WIDTH * HEIGHT - sum(row.count(0) for row in after)
        rank = act(
            points=points,
            clears=len(cleared),
            peak=max(profile),
            holes=sum(profile) - filled,
            roughness=sum(abs(a - b) for a, b in pairwise(profile)),
            landing=HEIGHT - drop,
            wells=_wells(profile),
        )["rank"]
        if best is None or rank > best[0]:
            best = (rank, after, piece, cleared, points)
    return best


def _pieces(seed):
    rng = Random(seed)
    while True:
        bag = list(range(1, len(MOTIFS) + 1))
        rng.shuffle(bag)
        yield from reversed(bag)


def opening(seed):
    """Group empty-board starts by their first two bags in exact draw order."""
    return tuple(islice(_pieces(seed), 2 * len(MOTIFS)))


def play(act, seed, record=None):
    board = (EMPTY,) * HEIGHT
    piece = cleared = ()
    score = lines = move = color = 0

    def snapshot():
        if record is not None:
            record(
                {
                    "board": board,
                    "score": score,
                    "lines": lines,
                    "move": move,
                    "piece": piece,
                    "cleared": cleared,
                    "color": color,
                }
            )

    snapshot()
    for color in islice(_pieces(seed), DROPS):
        choice = _choose(act, board, color)
        if choice is None:
            break
        _, board, piece, cleared, points = choice
        score += points
        lines += len(cleared)
        move += 1
        snapshot()
    return Trial(
        move == DROPS and lines >= TARGET, score, {"lines": lines, "moves": move}
    )


task = Task(
    "mosaic",
    f"Complete {DROPS} drops and clear at least {TARGET} rows. Maximize points. "
    "Rank each legal placement. Higher wins. Colorful rows and simultaneous "
    "clears earn bonus points. Minimize the resulting peak, buried holes and "
    "skyline roughness. Wells sum the squared depths of one-column gaps. "
    "The landing height uses the piece top before clearing.",
    ("points", "clears", "peak", "holes", "roughness", "landing", "wells"),
    {"rank": Output("points - peak - landing", -100000, 100000)},
    play,
    feedback=("lines", "moves"),
    case_group=opening,
)


CANDIDATES = {
    "smooth": {"rank": "points - 5 * roughness - 2 * peak"},
    "compact": {"rank": "points - 50 * holes - 2 * landing - roughness"},
    "level": {"rank": "points - 60 * holes - 16 * roughness - 20 * peak"},
    "seal": {"rank": "points - 110 * holes - 10 * roughness - 5 * landing"},
    "balanced": {
        "rank": "points - 48 * holes - 7 * roughness - 5 * peak - 2 * landing"
    },
    # A deep open shaft can trap future pieces before it becomes a buried hole.
    "well_seal": {
        "rank": "points - 110 * holes - 10 * roughness - 5 * landing - 6 * wells"
    },
    "depth": {
        "rank": "points - 200 * holes - 15 * roughness - 15 * landing - 18 * wells"
    },
    "foundation": {
        "rank": "points - 300 * holes - 10 * roughness - 20 * landing - 20 * wells"
    },
}
