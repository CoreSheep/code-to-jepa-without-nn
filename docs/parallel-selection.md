# Parallel simulation during policy selection

Run independent cases in local processes. The parent coordinates a single agent or a [team](agent-teams.md) and decides whether to accept an edit after scoring the paired batches. The same worker pool serves all rounds and the automatic final test. A deferred test starts a new pool and may use a different worker count.

```sh
export PYTHONPATH="$PWD/src"  # Skip if Trinkle is installed
python -m trinkle optimize examples.catch:task --agent examples.catch:coach \
  --workers 2 --rounds 1 --seed 15 --defer-test --out output/catch-parallel
python -m trinkle test examples.catch:task --workers 2 --run output/catch-parallel
```

The example runs offline. Serial execution usually wins for such short trials. Measure wall time and memory on your simulator before increasing the worker count.

```python
from examples.catch import coach
from trinkle import optimize, run_test

if __name__ == "__main__":
    task = "examples.catch:task"
    out = "output/python-parallel"
    optimize(task, coach, out=out, workers=2, seed=15, rounds=1, defer_test=True)
    print(run_test(task, out=out, workers=2)["test"])
```

- Use a built-in name or trusted `module:task` for 2–32 workers. In-memory `Task` objects and complete Python policies require the default `workers=1`. See [process boundaries](batch.md).
- Each trial must reset all state. Reports follow seed order. Invalid actions in validation or testing count as failures with a null score. Simulation errors propagate.
- A fixed seed reproduces the selection cases. The final test draws fresh cases after freezing the policy. Only training metrics enter prompts.
