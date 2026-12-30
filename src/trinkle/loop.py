"""Between-run policy revision with paired comparisons and a one-way audit."""

import json
from collections.abc import Callable
from pathlib import Path
from statistics import fmean

from . import presets, records
from .batch import Evaluator
from .eval import Task, beats
from .memory import replay
from .policy import InvalidPolicy, Policy
from .search import Search
from .splits import (
    AUDIT,
    CONFIRMATION,
    DEVELOPMENT,
    VALIDATION,
    SplitPlan,
    check_test,
    draw_test,
)
from .team import AgentTeam, TeamUnavailable

__all__ = ["AUDIT", "CONFIRMATION", "DEVELOPMENT", "beats", "optimize", "run_test"]


def _score(runner, seeds, policy, side, ledger):
    """Persist each ordered result before requesting the next case."""
    rows = [] if ledger is None else ledger.rows[side]
    missing = seeds[len(rows) :]
    for seed, row in zip(missing, runner.rows(missing, policy), strict=True):
        if ledger is not None:
            ledger.save(side, seed, row)
        rows.append(row)
    scores = [row["score"] for row in rows]
    return {
        "task": runner.task.name,
        "seeds": seeds,
        "trials": rows,
        "passes": sum(row["passed"] for row in rows),
        "total": len(rows),
        "mean": fmean(scores) if None not in scores else None,
    }


def _compare(baseline, selected):
    fields = ("passes", "total", "mean")
    pairs = list(zip(baseline["trials"], selected["trials"], strict=True))
    return {
        "baseline": {k: baseline[k] for k in fields},
        "selected": {k: selected[k] for k in fields},
        "gained": sum(not a["passed"] and b["passed"] for a, b in pairs),
        "lost": sum(a["passed"] and not b["passed"] for a, b in pairs),
    }


def _paired(runner, cases, initial, current, path, ledger=None):
    baseline = _score(runner, cases, initial, "baseline", ledger)
    selected = (
        _score(runner, cases, current, "selected", ledger)
        if initial != current
        else baseline
    )
    records.write(path, {"baseline": baseline, "selected": selected})
    return _compare(baseline, selected)


def _freeze(runner, out, best, initial, current, plan, decisions, train, search):
    """Lock both policies and the split before reporting validation scores."""
    ext = best.suffix
    sources = {
        best.name: records.serialize(current),
        f"initial{ext}": records.serialize(initial),
        "plan.json": records.serialize(plan),
    }
    strategy = None
    if search.memory is not None:
        strategy = search.memory.data()
        search.memory = None
        strategies = replay(strategy)
        records.write(out / "strategy.json", strategy)
        sources["strategy.json"] = records.serialize(strategy)
        if plan.get("export_preset"):
            sources.update(presets.export(runner.task, plan, strategies, out))
    for name, source in sources.items():
        if (out / name).read_bytes() != source:
            raise RuntimeError(f"{name} changed outside the experiment")
    hashes = {name: records.digest(source) for name, source in sources.items()}
    records.write(out / "selection.json", hashes)
    validation = _paired(
        runner, plan["validation"], initial, current, out / "validation.json"
    )
    result = {
        "task": runner.task.name,
        "accepted": decisions.count("accept"),
        "rounds": len(decisions),
        "decisions": decisions,
        "train": train,
        "validation": validation,
        "test": None,
        "policy": str(best),
        "sha256": hashes[best.name],
    }
    if search.totals:
        result["team"] = search.totals
    if strategy is not None:
        result["memory"] = {
            key: strategy[key]
            for key in (
                "mode",
                "calls",
                "scored",
                "opportunities",
                "skips",
                "promotions",
            )
        }
    if search.retries:
        result["sdk_retries"] = search.retries
    if "preset.json" in hashes:
        result["preset_sha256"] = hashes["preset.json"]
    records.write(out / "summary.json", result)
    return result


def run_test(task: Task | str, *, out: Path, workers: int = 1, resume=False):
    """Score one frozen pair or finish an interrupted test on its original cases."""
    with Evaluator(task, workers) as runner:
        return _run_test(runner, out=out, resume=resume)


def _run_test(runner, *, out, resume=False):
    out = Path(out)
    with records.locked_selection(out, resume) as hashes:
        return _test_locked(runner, out, hashes, resume)


def _test_locked(runner, out, hashes, resume):
    task = runner.task

    def checked_file(name):
        source = (out / name).read_bytes()
        if records.digest(source) != hashes.get(name):
            raise ValueError(f"{name} changed after selection")
        return source.decode("utf-8")

    plan = json.loads(checked_file("plan.json"))
    if plan.get("export_preset"):
        raise ValueError("A preset source cannot enter the test stage")
    if "memory" in plan.get("team", {}):
        replay(json.loads(checked_file("strategy.json")))
    result = json.loads((out / "summary.json").read_bytes())
    if plan.get("task_revision") != task.revision:
        raise ValueError("Task revision changed after selection")
    if plan["contract"] != records.task_contract(task) or task.name != result["task"]:
        raise ValueError("Use the same task as the frozen experiment")
    ext = plan["mode"]
    if ext not in ("json", "py"):
        raise ValueError("Invalid policy mode")
    initial = checked_file(f"initial.{ext}")
    current = checked_file(f"best.{ext}")
    if result["test"] is not None:
        raise ValueError("This run has already completed its test")
    if result["sha256"] != hashes[f"best.{ext}"]:
        raise ValueError("Summary does not match the frozen policy")
    if ext == "json":
        initial, current = json.loads(initial), json.loads(current)
    runner.check_policy(initial)
    runner.check_policy(current)
    draw = None if resume else draw_test(plan, task.case_group)
    with records.test_ledger(out, hashes, result, plan["audit_size"], draw) as ledger:
        if resume:
            check_test(plan, task.case_group, ledger.seeds)
        comparison = _paired(
            runner, ledger.seeds, initial, current, out / "audit.json", ledger
        )
    result.update(
        test=comparison,
        baseline_audit=comparison["baseline"],
        audit=comparison["selected"],
    )
    records.write(out / "summary.json", result)
    return result


def optimize(
    task: Task | str,
    agent: Callable[[str], str] | AgentTeam,
    *,
    out: Path,
    rounds=3,
    trials=None,
    audit=None,
    train_size=None,
    validation_size=None,
    test_size=None,
    defer_test=False,
    seed=None,
    initial: Policy | None = None,
    python=False,
    workers: int = 1,
    preset: Path | None = None,
    preset_sha256: str | None = None,
    export_preset: bool = False,
    cold_start: bool = False,
    test_exclude: tuple[int, ...] = (),
):
    """Tune on train_size cases, confirming edits on new validation_size batches.

    Compare the frozen pair on a separate validation_size batch. Set defer_test
    when comparing runs, then call run_test on only the chosen experiment.
    A preset source must defer testing permanently. A cold comparison imports
    only the scenario exclusions. test_exclude reserves other runs' selection
    cases and equivalent groups from the final draw.
    """
    if not isinstance(agent, AgentTeam) and not callable(agent):
        raise TypeError("Agent must take a prompt and return policy text")
    if trials is not None and train_size is not None:
        raise ValueError("Use train_size or legacy trials, not both")
    if audit is not None and test_size is not None:
        raise ValueError("Use test_size or legacy audit, not both")
    team = agent.plan() if isinstance(agent, AgentTeam) else None
    if team and "memory" in team and (python or isinstance(initial, str)):
        raise ValueError("Team memory supports JSON rules only")
    if export_preset and not defer_test:
        raise ValueError("Export requires defer_test=True")
    if type(cold_start) is not bool or (cold_start and preset is None):
        raise ValueError("Cold start requires a reviewed preset for matched exclusions")
    if not isinstance(test_exclude, tuple) or any(
        type(s) is not int
        or (s not in DEVELOPMENT and s not in CONFIRMATION and s not in VALIDATION)
        for s in test_exclude
    ):
        raise ValueError("Only selection case IDs can be excluded from a test")
    batch = 4 if trials is None else trials
    if test_size is None:
        test_size = 8 if audit is None else audit
    with Evaluator(task, workers) as runner:
        runner.check_policy(initial, python=python)
        strategies, options = presets.prepare(
            runner.task,
            team,
            "py" if python else "json",
            preset=preset,
            digest=preset_sha256,
            export=export_preset,
        )
        if team:
            options.update(agent="team", team=team)
        if cold_start:
            strategies = None
            options["cold_start"] = True
        if test_exclude:
            options["test_exclude"] = sorted(set(test_exclude))
        split = SplitPlan.draw(
            rounds=rounds,
            train_size=batch if train_size is None else train_size,
            validation_size=batch if validation_size is None else validation_size,
            test_size=test_size,
            seed=seed,
            group=runner.task.case_group,
            exclude=options.get("lineage"),
        )
        return _select(
            runner,
            agent,
            split,
            Path(out),
            seed,
            initial,
            python,
            defer_test,
            options,
            strategies,
        )


def _select(
    runner, agent, split, out, seed, initial, python, defer_test, options, strategies
):
    task = runner.task
    if initial is None:
        initial = task.baseline(python)
    if isinstance(initial, dict):
        initial = task.baseline() | initial
    if isinstance(initial, str) != python:
        raise ValueError("Initial policy must match the selected mode")
    out.mkdir(parents=True, exist_ok=False)
    ext = "py" if python else "json"
    plan = {
        **split.data(),
        "task": task.name,
        "mode": ext,
        "agent": getattr(agent, "label", "custom"),
        "contract": records.task_contract(task),
        "seed": seed,
        **options,
    }
    if task.revision is not None:
        plan["task_revision"] = task.revision
    records.write(out / "plan.json", plan)
    current = initial
    reference = runner.evaluate(split.train, current)
    baseline = reference.data()
    records.write(out / "baseline.json", baseline)
    records.write(out / f"initial.{ext}", initial)
    best = out / f"best.{ext}"
    records.write(best, current)
    search = Search(agent, runner, len(split.confirmation), strategies)
    decisions = []
    for i, fresh in enumerate(split.confirmation):
        prefix = out / f"round-{i + 1:03}"
        event = {"round": i + 1, "decision": "reject", "stage": "development"}
        try:
            proposal, candidate = search.propose(current, reference, event)
            records.write(prefix.with_suffix(".policy." + ext), proposal)
            event["development"] = candidate.data()
            if beats(candidate, reference):
                event["stage"] = "confirmation"
                control = runner.evaluate(fresh, current)
                check = runner.evaluate(fresh, proposal)
                event["confirmation"] = {
                    "reference": control.data(),
                    "candidate": check.data(),
                }
                if beats(check, control):
                    event["decision"] = "accept"
                    current, reference = proposal, candidate
                    records.write(best, current)
            search.remember(event, proposal, candidate)
        except InvalidPolicy as exc:
            event.update(decision="invalid", error=str(exc))
            search.remember(event)
        except TeamUnavailable as exc:
            event.update(decision="error", error=str(exc))
        with (out / "events.jsonl").open("a") as log:
            print(json.dumps(event, allow_nan=False), file=log)
        if event["decision"] == "error":
            raise TeamUnavailable(event["error"])
        decisions.append(event["decision"])

    result = _freeze(
        runner,
        out,
        best,
        initial,
        current,
        plan,
        decisions,
        _compare(baseline, reference.data()),
        search,
    )
    return result if defer_test else _run_test(runner, out=out)
