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
- Use 1 to 32 workers. Trinkle caps the pool at the number of cases. Each worker loads the task once and checks its declaration and optional revision against the parent. Reset all state at the start of each trial. Keep case outputs independent.
- Parallel evaluation supports baseline and JSON rule policies. Keep complete Python policies on one worker for [Docker isolation](feedback.md#complete-python-policies). The same pool can score [selection rounds and the frozen test](parallel-selection.md) in order.
- Run only trusted simulator modules. Workers remove `*_API_KEY` environment variables before resolving the task. They still have access to local files and other environment variables.

## Worker scaling on Apple M4 Pro

Each cell is the median wall time in seconds across three independent CLI launches, including Python startup, simulator setup, worker creation and shutdown. Each workload used the same ordered development seeds starting at 100000. All 36 calls returned exactly the same JSON as the serial reference for their task.

| Task | Cases | 1 process | 2 processes | 4 processes | 8 processes |
|---|---:|---:|---:|---:|---:|
| Catch | 32 | **0.071** | 0.131 | 0.135 | 0.146 |
| Pen spin | 32 | 4.284 | 2.358 | 1.314 | **0.803** |
| Atari | 12 | 22.325 | 13.346 | 6.863 | **5.563** |

Eight workers cut elapsed time by a factor of 5.34 for pen spin and 4.01 for Atari. The small catch task ran fastest in a single process. These are local evaluation timings. They exclude proposal generation, policy selection and video rendering. They do not predict distributed throughput or end-to-end learning speed.

[Raw measurements](../validation/worker-scaling.csv) · [Benchmark](../validation/worker_scaling.py)

```sh
.venv/bin/python -m validation.worker_scaling > output/worker-scaling.csv
```
