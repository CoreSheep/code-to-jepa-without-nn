"""A tactical rule against a seeded uniform opponent in PettingZoo."""

from trinkle import Output, Trial
from trinkle.adapters.pettingzoo import aec_task


def make_env():
    import pettingzoo

    return pettingzoo.make("aec", "classic/tictactoe-v3")


LINES = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)


def observe(state, legal):
    board = state["observation"].reshape(9, 2)

    def completion(side):
        for line in LINES:
            if sum(int(board[i, side]) for i in line) == 2:
                for i in line:
                    if i in legal:
                        return i
        return -1

    preferred = next(i for i in (4, 0, 2, 6, 8, 1, 3, 5, 7) if i in legal)
    return {"win": completion(0), "block": completion(1), "preferred": preferred}


task = aec_task(
    name="tictactoe",
    goal="Win as player 1. win and block are immediate moves or -1. preferred is always legal.",
    inputs=("win", "block", "preferred"),
    outputs={
        "move": Output("win if win >= 0 else block if block >= 0 else preferred", 0, 8)
    },
    seat="player_1",
    make_env=make_env,
    observe=observe,
    action=lambda output: round(output["move"]),
    opponent=lambda player, state, legal, rng: rng.choice(legal),
    score=lambda end: Trial(
        end.terminated and end.total_reward > 0, end.total_reward, {"moves": end.steps}
    ),
    max_steps=9,
    feedback=("moves",),
)
