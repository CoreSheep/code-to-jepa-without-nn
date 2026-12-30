"""Ordered evaluation of independent cases, with opt-in local process workers."""

import multiprocessing
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import asdict
from functools import cached_property, lru_cache, partial
from itertools import batched

from .eval import Report, Task, evaluate
from .policy import InvalidPolicy, Policy
from .records import task_contract
from .tasks import load

MAX_WORKERS = 32


def _prepare_worker():
    # Keep provider keys out of task imports without mutating the parent environment.
    for name in tuple(os.environ):
        if name.endswith("_API_KEY"):
            del os.environ[name]


# A Task may hold simulator closures. Resolve it once inside each spawned process.
@lru_cache(maxsize=1)
def _worker_task(spec):
    name, contract, revision = spec
    task = load(name)
    if task.revision != revision or task_contract(task) != contract:
        raise ValueError(f"Worker task {name} has a different revision or declaration")
    return task


def _score(spec, policy, cases):
    return evaluate(_worker_task(spec), cases, policy)


def _row(task, policy, case):
    if not isinstance(task, Task):
        task = _worker_task(task)
    try:
        (trial,) = evaluate(task, [case], policy).trials
        return asdict(trial)
    except InvalidPolicy as exc:
        return {"passed": False, "score": None, "error": str(exc)}


def _cases(seeds):
    cases = tuple(seeds)
    if any(type(s) is not int for s in cases) or len(set(cases)) != len(cases):
        raise ValueError("Provide distinct integer case IDs")
    return cases


class Evaluator(AbstractContextManager):
    """One local executor per experiment. The parent owns selection and agents."""

    def __init__(self, task: Task | str, workers: int):
        if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
            raise ValueError(f"workers must be an integer in 1..{MAX_WORKERS}")
        if type(task) is not str and (workers != 1 or not isinstance(task, Task)):
            raise TypeError("Provide a built-in name or trusted module:task")
        self.spec = task
        self.workers = workers
        self._pool = None

    @cached_property
    def task(self) -> Task:
        return load(self.spec) if isinstance(self.spec, str) else self.spec

    @cached_property
    def worker_spec(self):
        return self.spec, task_contract(self.task), self.task.revision

    @property
    def pool(self):
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                self.workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_prepare_worker,
            )
        return self._pool

    def __exit__(self, *exc):
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)

    def check_policy(self, policy, *, python=False):
        if self.workers == 1:
            return
        if python or isinstance(policy, str):
            raise TypeError(
                "Full Python policies require workers=1 for Docker isolation"
            )
        # Do not let arbitrary objects enter the worker serialization protocol.
        if policy is not None and (
            type(policy) is not dict
            or any(type(k) is not str or type(v) is not str for k, v in policy.items())
        ):
            raise TypeError("Parallel evaluation expects a dictionary of rule strings")

    def evaluate(self, seeds, policy) -> Report:
        """Fail fast during selection. Bound the number of submitted chunks."""
        if self.workers == 1:
            return evaluate(self.task, seeds, policy)
        self.check_policy(policy)
        cases = _cases(seeds)
        if not cases:
            raise ValueError("Provide distinct integer case IDs")
        size = 1 + (len(cases) - 1) // (4 * self.workers)
        batches = self.pool.map(
            partial(_score, self.worker_spec, policy), batched(cases, size)
        )
        reports = tuple(batches)
        return Report(
            reports[0].task,
            cases,
            tuple(trial for report in reports for trial in report.trials),
        )

    def rows(self, seeds, policy):
        """Yield each held-out outcome in order, retaining every invalid action."""
        self.check_policy(policy)
        cases = _cases(seeds)
        if self.workers == 1:
            yield from map(partial(_row, self.task, policy), cases)
        else:
            score = partial(_row, self.worker_spec, policy)
            for batch in batched(cases, 4 * self.workers):
                yield from self.pool.map(score, batch)


def evaluate_batch(
    name: str,
    seeds: Iterable[int],
    policy: Policy | None = None,
    *,
    workers: int = 1,
) -> Report:
    """Evaluate an importable task in seed order. Each trial must reset its state."""
    with Evaluator(name, workers) as runner:
        return runner.evaluate(seeds, policy)
