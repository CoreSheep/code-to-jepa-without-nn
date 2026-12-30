"""Ordered evaluation of independent cases, with opt-in local process workers."""

import multiprocessing
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from itertools import batched

from .eval import Report, evaluate
from .policy import Policy
from .tasks import load

MAX_WORKERS = 32


def _prepare_worker():
    # Keep provider keys out of task imports without mutating the parent environment.
    for name in tuple(os.environ):
        if name.endswith("_API_KEY"):
            del os.environ[name]


# A Task may hold simulator closures. Resolve it once inside each spawned process.
_worker_task = lru_cache(maxsize=1)(load)


def _score(name, policy, cases):
    return evaluate(_worker_task(name), cases, policy)


def evaluate_batch(
    name: str,
    seeds: Iterable[int],
    policy: Policy | None = None,
    *,
    workers: int = 1,
) -> Report:
    """Evaluate an importable task in seed order. Each trial must reset its state."""
    if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be an integer in 1..{MAX_WORKERS}")
    if type(name) is not str:
        raise TypeError("Provide a built-in name or trusted module:task")
    if workers == 1:
        return evaluate(load(name), seeds, policy)
    if isinstance(policy, str):
        raise TypeError("Full Python policies require workers=1 for Docker isolation")
    # Do not let arbitrary objects enter the worker serialization protocol.
    if policy is not None and (
        type(policy) is not dict
        or any(type(k) is not str or type(v) is not str for k, v in policy.items())
    ):
        raise TypeError("Parallel evaluation expects a dictionary of rule strings")
    cases = tuple(seeds)
    if (
        not cases
        or any(type(s) is not int for s in cases)
        or len(set(cases)) != len(cases)
    ):
        raise ValueError("Provide distinct integer case IDs")

    # Bound queued work while leaving slack for trials of uneven duration.
    workers = min(workers, len(cases))
    size = 1 + (len(cases) - 1) // (4 * workers)
    with ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_prepare_worker,
    ) as pool:
        batches = pool.map(partial(_score, name, policy), batched(cases, size))
        reports = tuple(batches)
    return Report(
        reports[0].task,
        cases,
        tuple(trial for report in reports for trial in report.trials),
    )
