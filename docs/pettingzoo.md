# Turn-based games with PettingZoo

Run a heuristic player against a fixed opponent in [Tic Tac Toe](https://pettingzoo.farama.org/environments/classic/tictactoe/). From the repository root, create a separate environment for the optional dependencies.

```sh
uv venv --python 3.12 output/pz
uv pip install --python output/pz/bin/python -e . 'pettingzoo[classic]==1.28.0'
output/pz/bin/python -m trinkle eval examples.tictactoe:task --seeds 40100,100007
output/pz/bin/python -m unittest discover -s tests -p test_pettingzoo_adapter.py
```

[Player one](../examples/tictactoe.py) takes an immediate win, blocks a threat or prefers the center and corners. Player two samples legal moves uniformly with a local seeded generator. Only a win passes. These two examples show a win and a draw against one opponent. They say little about performance against other strategies.

## Connect a game

Use [`aec_task`](../src/trinkle/adapters/pettingzoo.py) with the [PettingZoo AEC API](https://pettingzoo.farama.org/api/aec/), a fixed roster and zero-based discrete moves. The adapter returns a Trinkle `Task` for `eval` and `optimize`.

* Select one `seat`. Its `observe(state, legal)` extracts only declared scalar fields. Neither opponent observations nor raw `info` go to the policy. Keep callbacks trusted and stateless.
* Map policy outputs to an integer with `action`. Other seats use `opponent(player, state, legal, rng)`. The adapter enforces legal moves using masks in `info` or the observation. An illegal policy move raises `InvalidPolicy`. A broken opponent aborts evaluation.
* Set `max_steps` across all live moves. Dead turns receive `step(None)` and cost no moves. The scorer sees the controlled seat's termination, truncation or adapter cutoff. It gets the sum of that seat's instantaneous rewards, including rewards from opponents' moves. Adding cumulative rewards from `last()` again would double count them.
