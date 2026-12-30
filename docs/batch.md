# Evaluate independent cases in parallel

For long simulations, try two or four local processes and compare wall time with the default of one. Each worker loads its own simulator. Startup and memory costs can outweigh the savings for short runs.

```sh
.venv/bin/python -m trinkle eval penspin --workers 4 --seeds 100007,100001,100004,100003
```

With a built-in name or [trusted module task](feedback.md#bring-your-own-simulator), call `evaluate_batch` from an importable Python script. Guard the entry point so spawned workers can import the script safely.

```python
from trinkle.batch import evaluate_batch

if __name__ == "__main__":
    report = evaluate_batch(
        "examples.catch:task",
        [110, 8, 92, 0],
        {"target": "x + speed * seconds"},
        workers=2,
    )
    print(report.summary())
```

- Supply distinct integer seeds. The returned `Report` preserves their order, including failed trials. A simulator exception aborts the command before it writes a report.
- Use 1 to 32 workers. Trinkle caps the pool at the number of cases. Each worker loads the task once, so reset all state at the start of each trial. Keep case outputs independent.
- Parallel evaluation supports baseline and JSON rule policies. Keep complete Python policies on one worker for [Docker isolation](feedback.md#complete-python-policies). Optimization and the frozen test retain their normal execution order.
- Run only trusted simulator modules. Workers remove `*_API_KEY` environment variables before resolving the task. They still have access to local files and other environment variables.
