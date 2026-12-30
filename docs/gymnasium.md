# Single-agent Gymnasium tasks

Try the [CartPole rule](../examples/cartpole.py) from a checkout. The simulation setup already includes Gymnasium. For this example alone, run `python -m pip install -e . gymnasium==1.4.0` in a Python 3.12 virtual environment.

```sh
python -m trinkle init examples.cartpole:task
python -m trinkle eval examples.cartpole:task --seeds 40100,40101
```

The rule combines cart position, velocity, pole angle and angular velocity. Its sign chooses a left or right push. A pass requires the full 500 steps, a time-limit truncation and no physical failure.

To add another environment, copy the example and expose a `task` from your module. The [factory](../src/trinkle/adapters/gymnasium.py) returns a standard Trinkle `Task` for `eval` and [`optimize`](feedback.md#selection-and-evidence).

* `make_env()` creates a fresh environment. The adapter calls `reset(seed=...)` and closes it even on errors.
* `observe(state)` extracts exactly the declared finite numeric fields. Keep seeds and private state out of these fields. Only the scorer receives final `info`.
* `action(outputs)` maps bounded policy outputs into the environment's action space. The adapter checks membership before stepping.
* `score(episode)` returns a `Trial`. Define success using your task's rules. Gymnasium's [termination and truncation](https://gymnasium.farama.org/api/env/) signals can both be true. `episode.capped` means the adapter reached `max_steps` while both remained false.

These callbacks run as trusted local code. Only allow safe trial metrics in `feedback`. Use `case_group` if several seeds represent the same scenario.
