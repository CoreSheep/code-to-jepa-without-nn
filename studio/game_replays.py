"""Render deterministic game traces from frozen rule files. No policy logic lives here."""

import argparse
import hashlib
import itertools
import json
import subprocess
from functools import cache
from math import cos, pi, sin
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from trinkle.games import mosaic, orchard, slingshot
from trinkle.policy import checked, rules

SIZE = (1920, 1080)
FPS = 30
PAPER, INK, SOFT = "#F8F5E9", "#101D24", "#9EAFB0"
GREEN, GOLD, CORAL = "#C4ED86", "#FFCA63", "#FF876B"
COLORS = (INK, GREEN, "#62DDC1", "#83C5FF", "#B6A1FF", GOLD, CORAL)


@cache
def font(size, face):
    root = Path("/System/Library/Fonts")
    if (root / "Avenir Next.ttc").exists():
        if face == "mono":
            return ImageFont.truetype(root / "Menlo.ttc", size, index=1)
        return ImageFont.truetype(
            root / "Avenir Next.ttc", size, index=0 if face == "bold" else 5
        )
    return ImageFont.truetype(
        {
            "mono": "DejaVuSansMono.ttf",
            "bold": "DejaVuSans-Bold.ttf",
            "body": "DejaVuSans.ttf",
        }[face],
        size,
    )


def label(d, xy, text, size, color=PAPER, face="bold", anchor="lm"):
    d.text(xy, str(text), color, font=font(size, face), anchor=anchor)


def scene(number, title, accent, goal, stats, progress, caption):
    image = Image.new("RGB", SIZE, INK)
    d = ImageDraw.Draw(image)
    d.rounded_rectangle((94, 88, 178, 146), 16, accent)
    label(d, (136, 118), number, 32, INK, "mono", "mm")
    label(d, (202, 118), "TRINKLE   /   ARCADE", 28, SOFT, "mono")
    label(d, (86, 282), title, 92)
    for i, line in enumerate(goal):
        label(d, (95, 382 + i * 49), line, 35, PAPER, "body")
    for i, (name, value) in enumerate(stats):
        y = 597 + i * 95
        d.line((96, y - 50, 576, y - 50), "#34454B", 2)
        label(d, (96, y), name.upper(), 28, SOFT, "mono")
        label(d, (576, y), value, 44, accent if not i else PAPER, "bold", "rm")
    label(d, (95, 919), caption, 27, accent, "mono")
    d.rounded_rectangle((96, 967, 576, 978), 6, "#34454B")
    if progress:
        d.rounded_rectangle((96, 967, 96 + 480 * progress, 978), 6, accent)
    return image, d


def motions(board, direction):
    """Match moving tiles to the simulator's destinations before the spawn."""
    for lane in orchard.LANES[direction]:
        occupied = [i for i in lane if board[i]]
        dest = 0
        while occupied:
            i = occupied.pop(0)
            yield i, lane[dest]
            if occupied and board[i] == board[occupied[0]]:
                yield occupied.pop(0), lane[dest]
            dest += 1


def fruit(d, i, value, scale=1, origin=None, t=1):
    y, x = divmod(i, 5)
    if origin is not None:
        row, col = divmod(origin, 5)
        x, y = col + (x - col) * t, row + (y - row) * t
    x, y = 868 + 182 * x, 176 + 182 * y
    r = 84 * scale
    palette = (
        "#E4ECD9",
        GREEN,
        "#66D6AF",
        "#64C6DF",
        "#ABACFF",
        GOLD,
        CORAL,
        "#FF8FA7",
    )
    color = palette[(value // 3).bit_length() - 1]
    d.rounded_rectangle((x - r, y - r, x + r, y + r), 24, color)
    label(
        d,
        (x, y + 3),
        value,
        round((66 if value < 100 else 60) * scale),
        INK,
        "bold",
        "mm",
    )


def orchard_frame(prev, state, step):
    moving = 0 < step < 5
    info = prev if moving else state
    image, d = scene(
        "08",
        "Orchard",
        GREEN,
        ("Merge matching tiles.", "Reach 384 in 160 moves."),
        (
            ("Largest", info["peak"]),
            ("Points", f"{info['score']:,}"),
            ("Swipe", state["direction"].upper() or "READY"),
        ),
        state["move"] / orchard.LIMIT,
        f"MOVE  {state['move']:03} / {orchard.LIMIT}",
    )
    d.rounded_rectangle((754, 62, 1710, 1018), 47, "#25353D")
    for row in range(5):
        for col in range(5):
            x, y = 868 + 182 * col, 176 + 182 * row
            d.rounded_rectangle((x - 84, y - 84, x + 84, y + 84), 24, "#35464D")
    for k in range(-48, 49, 24):
        d.line((1232 + k - 25, 540 + k + 25, 1232 + k + 25, 540 + k - 25), "#52666B", 8)
    if moving:
        board = sum(prev["board"], ())
        for src, dst in motions(board, state["direction"]):
            fruit(d, dst, board[src], origin=src, t=1 - (1 - step / 5) ** 2)
    else:
        for i, v in enumerate(sum(state["board"], ())):
            if v > 0:
                fruit(
                    d, i, v, 0.78 if step == 5 and divmod(i, 5) == state["spawn"] else 1
                )
    return image


def mosaic_frame(prev, state, step):
    settled = step == 0 or step >= 9
    info = state if settled else prev
    image, d = scene(
        "09",
        "Mosaic",
        GOLD,
        ("Clear 22 rows in 60 drops.", "Mix colors for bonus points."),
        (
            ("Rows", info["lines"]),
            ("Points", f"{info['score']:,}"),
            ("Goal", mosaic.TARGET),
        ),
        state["move"] / mosaic.DROPS,
        f"DROP  {state['move']:02} / {mosaic.DROPS}",
    )
    d.rounded_rectangle((957, 67, 1507, 1013), 36, "#25353D")

    def tile(x, y, v):
        x, y = 970 + 66 * x, 80 + 66 * y
        d.rounded_rectangle(
            (x + 3, y + 3, x + 62, y + 62), 11, COLORS[v] if v else "#2D4048"
        )
        if v:
            d.line((x + 17, y + 14, x + 49, y + 14), PAPER, 3)

    for y, row in enumerate(info["board"]):
        for x, v in enumerate(row):
            tile(x, y, v)
    if not settled:
        height = min(y for x, y in state["piece"])
        for x, y in state["piece"]:
            tile(x, y - height * (1 - min(1, step / 7) ** 2), state["color"])
        if step == 8:
            for y in state["cleared"]:
                d.rounded_rectangle((973, 83 + y * 66, 1494, 142 + y * 66), 9, PAPER)
    for i in range(mosaic.TARGET):
        y = 986 - i * 42
        d.rounded_rectangle(
            (1550, y - 19, 1612, y), 6, GOLD if i < info["lines"] else "#34454B"
        )
    return image


def sling_frame(states, index):
    s = states[index]
    image, d = scene(
        "10",
        "Slingshot",
        CORAL,
        ("Hit at least six targets.", "Catch all seven returns."),
        (("Hits", s["score"]), ("Catches", s["catches"]), ("Bounces", s["bounces"])),
        s["catches"] / slingshot.SHOTS,
        s["phase"].upper(),
    )

    # Screen coordinates are in the same 16:9 space as the physics trace.
    def point(x, y):
        return 644 + 1.25 * x, 202 + 1.25 * y

    d.rounded_rectangle((621, 179, 1867, 900), 42, "#25353D")
    d.rectangle((*point(0, 0), *point(960, 540)), "#1C3039")
    for x in range(30, 960, 45):
        for y in range(30, 540, 45):
            d.circle(point(x, y), 2, "#41535A")
    for x in (0, 960):
        d.line((point(x, 0), point(x, 540)), SOFT, 4)
    center = point(s["target_x"], s["target_y"])
    if not s["hit"]:
        for r, c in ((29, CORAL), (19, PAPER), (10, CORAL)):
            d.circle(center, r, c)
    else:
        age = next((k for k in range(1, 21) if not states[index - k]["hit"]), 21)
        if age < 21:
            d.circle(center, 30 + age * 3, outline=CORAL, width=7 - age // 4)
            for k in range(8):
                a = k * pi / 4
                d.circle(
                    (
                        center[0] + cos(a) * (42 + age * 4),
                        center[1] + sin(a) * (42 + age * 4),
                    ),
                    6 - age / 4,
                    GOLD,
                )
    x = s["launcher_x"]
    left, right = (
        point(x + side * slingshot.HALF_SPAN, slingshot.LAUNCH_Y) for side in (-1, 1)
    )
    ball = point(s["x"], s["y"])
    for k, frame in enumerate(states[max(0, index - 18) : index]):
        if frame["phase"] == "flight":
            d.circle(
                point(frame["x"], frame["y"]),
                2 + k / 2,
                "#A97D52" if k < 10 else "#DCA657",
            )
    d.line((left, point(x, 487), right), GREEN, 18, joint="curve")
    d.line((point(x, 481), point(x, 522)), GREEN, 19)
    d.line(
        (left, ball, right) if s["phase"] in ("pull", "release") else (left, right),
        PAPER,
        5,
    )
    for end in (left, right):
        d.circle(end, 11, GREEN)
    d.circle(ball, 13, GOLD)
    d.circle((ball[0] - 4, ball[1] - 4), 4, PAPER)
    return image


GAMES = {"08-orchard": orchard, "09-mosaic": mosaic, "10-slingshot": slingshot}


def frames(game, states):
    if game is slingshot:
        for i in range(0, len(states), slingshot.FPS // FPS):
            yield sling_frame(states, i)
        last = sling_frame(states, len(states) - 1)
    else:
        render, steps = (orchard_frame, 6) if game is orchard else (mosaic_frame, 10)
        yield render(states[0], states[0], 0)
        for prev, state in itertools.pairwise(states):
            for step in range(1, steps + 1):
                yield render(prev, state, step)
        last = render(states[-1], states[-1], 0)
    for _ in range(FPS):
        yield last


def export(run, out, seed):
    summary = json.loads((run / "summary.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    for name, game in GAMES.items():
        key = game.task.name
        frozen = json.loads((run / key / "freeze.json").read_bytes())
        if (
            hashlib.sha256(Path(game.__file__).read_bytes()).hexdigest()
            != frozen["game_sha256"]
        ):
            raise ValueError(f"{key} simulator changed since selection")
        source = (run / key / "best.json").read_bytes()
        if hashlib.sha256(source).hexdigest() != summary[key]["sha256"]:
            raise ValueError(f"{key} policy differs from the frozen selection")
        trace = []
        trial = game.play(
            checked(game.task, rules(game.task, json.loads(source))), seed, trace.append
        )
        print(name, seed, trial, flush=True)
        args = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{SIZE[0]}x{SIZE[1]}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / f"{name}.mp4"),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
            for image in frames(game, trace):
                encoder.stdin.write(image.tobytes())
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=40100)
    args = cli.parse_args()
    export(args.run, args.out, args.seed)
