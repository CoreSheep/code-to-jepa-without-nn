"""Matched offline comparisons. See memory-protocol.md. Never open a test here."""

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from itertools import combinations, count, product
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

from examples import catch
from trinkle import AgentTeam, Output, Task, TeamMember, Trial, optimize, records
from trinkle.games import orchard
from trinkle.splits import SplitPlan

MODES = ("off", "fixed", "adaptive", "extra")
SIZES = {"catch": (16, 64), "drift": (48, 64), "orchard": (16, 12)}
EXTRAS = (4, 6, 8, 10)
BLOCKS = ROUNDS = 12


def world(seed):
    return seed // 4


def intercept(act, seed):
    rng = Random(world(seed))
    x, speed, t = rng.uniform(-5, 5), rng.uniform(1, 3), rng.uniform(0.75, 2)
    accel, wind = rng.uniform(-0.5, 0.5), rng.uniform(-1, 1)
    target = act(x=x, speed=speed, seconds=t, accel=accel, wind=wind)["target"]
    actual = x + t * (speed * (1 - 0.18 * t) + 0.5 * accel * t + 0.32 * wind)
    miss = abs(target - actual)
    return Trial(miss < 0.25, -miss, {"miss": miss})


drift = Task(
    "drift",
    "Intercept a moving object subject to wind, drag and acceleration.",
    ("x", "speed", "seconds", "accel", "wind"),
    {"target": Output("x", -100, 100)},
    intercept,
    feedback=("miss",),
    case_group=world,
    revision="drift-v1",
)
TASKS = {"catch": catch.task, "drift": drift, "orchard": orchard.task}
# Signed terms and natural step sizes for coordinate and two-coordinate search.
MODELS = {
    "drift": (
        "target",
        (
            "x + {} * speed * seconds + {} * accel * seconds * seconds"
            " + {} * wind * seconds - {} * speed * seconds * seconds"
        ),
        (0.5, 0.25, 0.25, 0.125),
    ),
    "orchard": (
        "priority",
        "gain + {} * space + {} * pairs + {} * ready + {} * corner - {} * rough",
        (15, 6, 1, 1, 1),
    ),
}


def propose(name, author, data, index=0):
    output, template, scales = MODELS[name]

    def weights(policy):
        # Both templates have exactly one nonnegative literal per term.
        terms = re.findall(r"\d+(?:\.\d+)?(?:e-?\d+)?", policy[output])
        return tuple(map(float, terms)) or (0,) * len(scales)

    center = weights(data["incumbent"])
    seen = {weights(p["proposal"]) for p in data["previous"] if "proposal" in p}
    seen.add(center)
    # Use the same sampling stream in a paired comparison, regardless of advice.
    rng = Random(json.dumps([author, sorted(seen), data["feedback"]], sort_keys=True))
    moves = []
    width = 1 if author == "axis" else 2
    for axes in combinations(range(len(scales)), width):
        for step in (0.5, 1, 2):
            for signs in product((-1, 1), repeat=width):
                move = list(center)
                for i, sign in zip(axes, signs, strict=True):
                    move[i] += step * scales[i] * sign
                if all(0 <= v <= 6 * s for v, s in zip(move, scales, strict=True)):
                    moves.append(tuple(move))
    rng.shuffle(moves)
    if card := data.get("memory"):
        old = weights(card["changes"])
        seen.add(old)
        if card["advice"] == "explore":
            # Prefer directions orthogonal or opposite to the remembered step.
            def aligned(move):
                return (
                    sum(
                        (m - c) * (o - c) / (s * s)
                        for m, c, o, s in zip(move, center, old, scales, strict=True)
                    )
                    > 0
                )

            moves.sort(key=aligned)
        elif card["gained"] or card["mean_delta"] > 0:
            moves.insert(
                0, tuple((a + b) / 2 for a, b in zip(center, old, strict=True))
            )
    choice = list(dict.fromkeys(m for m in moves if m not in seen))[index]
    return json.dumps({output: template.format(*choice)})


def context(prompt):
    return json.loads(prompt.split("\n", 1)[1])


@dataclass(frozen=True)
class ExtraTeam(AgentTeam):
    """Validation-only allocation. Search still owns all scoring and ranking."""

    wave: count = field(default_factory=lambda: count(1), compare=False)

    def plan(self):
        return {**super().plan(), "extra_proposal_rounds": list(EXTRAS)}

    def propose(self, prompts):
        answers = super().propose(prompts)
        if prompts and "challenge" not in context(next(iter(prompts.values()))):
            i = next(self.wave)
            if i in EXTRAS:
                member = self.members[EXTRAS.index(i) % 2]
                answers.append((member.name, member.agent(prompts[member.name], 1)))
        return answers


def team(name, mode, *, usage=None):
    from trinkle import MemoryConfig

    def member(author):
        def answer(prompt, index=0):
            if name == "catch":
                reply = getattr(catch, author)(prompt)
            else:
                reply = propose(name, author, context(prompt), index)
            if usage is not None:
                usage.append((len(prompt.encode()), len(reply.encode())))
            return reply

        return TeamMember(author, answer, stateless=True, revision="local-rule-v1")

    authors = ("early", "late") if name == "catch" else ("axis", "mix")
    cls = ExtraTeam if mode == "extra" else AgentTeam
    return cls(
        [member(a) for a in authors],
        parallelism=2,
        challenge=name == "catch",
        memory=MemoryConfig(
            mode="fixed" if mode == "extra" else mode,
            probe_calls=4 if mode == "adaptive" else 0,
        ),
    )


def blocks(name):
    """Allocate all cases before running any search. Never consult outcomes."""
    group = TASKS[name].case_group or int
    train, val = SIZES[name]
    seen, held, excluded, plans = set(), set(), set(), []
    for seed in count(1001):
        split = SplitPlan.draw(
            rounds=ROUNDS,
            train_size=train,
            validation_size=val,
            test_size=64,
            seed=seed,
            group=TASKS[name].case_group,
        )
        plan = json.loads(json.dumps(split.data()))
        cases = plan["development"] + plan["confirmation"] + plan["validation"]
        keys = set(map(group, cases))
        validation = set(map(group, split.validation))
        if held & keys or seen & validation:
            continue
        seen.update(keys)
        held.update(validation)
        excluded.update(cases)
        plans.append((seed, plan))
        if len(plans) == BLOCKS:
            break
    return plans, tuple(sorted(excluded))


def read(path):
    return json.loads(path.read_text())


def measure(name, mode, out, seed, plan, excluded, **options):
    train, val = SIZES[name]
    limit = (4 if name == "catch" else 2) * ROUNDS + len(EXTRAS)
    task = TASKS[name]
    usage, times = [], []

    def timed(act, case):
        trial = task.run(act, case)
        times.append(perf_counter() - start)
        return trial

    start = perf_counter()
    result = optimize(
        replace(task, run=timed),
        team(name, mode, usage=usage),
        rounds=ROUNDS,
        train_size=train,
        validation_size=val,
        test_size=64,
        seed=seed,
        out=out,
        defer_test=True,
        test_exclude=excluded,
        **options,
    )
    elapsed = perf_counter() - start
    actual = read(out / "plan.json")
    if result["test"] is not None or any(plan[k] != actual[k] for k in plan):
        raise ValueError("Unmatched allocation or premature test")
    if actual.get("test_exclude", []) != list(excluded):
        raise ValueError("Missing test exclusion")
    if read(out / "initial.json") != task.baseline():
        raise ValueError("Initial policy differs")
    if len(usage) > limit or any(a + b > 16384 for a, b in usage):
        raise ValueError("Call or text budget exceeded")
    if len(times) > (limit + 1) * train + 2 * (ROUNDS + 1) * val:
        raise ValueError("Trial budget exceeded")
    events = [json.loads(s) for s in (out / "events.jsonl").read_text().splitlines()]
    strategy = read(out / "strategy.json") if mode != "off" else {}
    probes = strategy.get("rounds", [{} for _ in events])
    calls, trials, target = 0, train, None
    goal = train if name == "catch" else 3 * train // 4
    passes = result["train"]["baseline"]["passes"]
    statuses, unique = Counter(), set()

    def cost():
        return {"calls": calls, "trials": trials, "seconds": times[trials - 1]}

    if passes >= goal:
        target = cost()
    for event, probe in zip(events, probes, strict=True):
        calls += len(event["attempts"]) + probe.get("calls", 0)
        trials += train * (probe.get("status") == "scored")
        for a in event["attempts"]:
            statuses[a["status"]] += 1
            if a["status"] == "scored":
                trials += train
                unique.add(records.serialize(a["policy"]))
        if "confirmation" in event:
            trials += 2 * val
        if event["decision"] == "accept":
            passes = event["development"]["passes"]
        if passes >= goal and target is None:
            target = cost()
    trials += val * (1 + (read(out / "best.json") != task.baseline()))
    statuses.update(
        p.get("status") for p in probes if p.get("status") in {"invalid", "error"}
    )
    if (calls, trials) != (len(usage), len(times)) or statuses["error"]:
        raise ValueError("Accounting mismatch or failed local coach")
    validation = result["validation"]
    selected = read(out / "validation.json")["selected"]
    if selected["seeds"] != plan["validation"]:
        raise ValueError("Unmatched validation order")
    return {
        "mask": [r["passed"] for r in selected["trials"]],
        "baseline": validation["baseline"]["passes"],
        "passes": selected["passes"],
        "mean": selected["mean"],
        "gained": validation["gained"],
        "lost": validation["lost"],
        "calls": calls,
        "trials": trials,
        "seconds": elapsed,
        "target": target,
        "model_tokens": 0,
        "prompt_bytes": sum(p for p, _ in usage),
        "answer_bytes": sum(r for _, r in usage),
        "scored": statuses["scored"],
        "repeated": statuses["scored"] - len(unique),
        "duplicate": statuses["duplicate"],
        "invalid": statuses["invalid"],
        "errors": statuses["error"],
        "accepted": result["accepted"],
        "probes": strategy.get("calls", 0),
        "scored_probes": strategy.get("scored", 0),
        "promotions": strategy.get("promotions", 0),
        "opportunities": strategy.get("opportunities", 0),
        "skips": strategy.get("skips", 0),
    }


def run_block(job):
    root, name, i, seed, plan, excluded = job
    offset = i % len(MODES)
    arms = {}
    for mode in MODES[offset:] + MODES[:offset]:
        out = root / name / str(seed) / mode
        arms[mode] = measure(name, mode, out, seed, plan, excluded)
    return name, seed, arms


def paired(blocks, child, parent):
    won = lost = 0
    deltas = []
    for arms in blocks.values():
        a, b = arms[child]["mask"], arms[parent]["mask"]
        for new, old in zip(a, b, strict=True):
            won += new and not old
            lost += old and not new
        deltas.append((sum(a) - sum(b)) / len(a))
    rng = Random(2026)
    samples = sorted(fmean(rng.choices(deltas, k=len(deltas))) for _ in range(10_000))
    return {
        "gained": won,
        "lost": lost,
        "delta": fmean(deltas),
        "interval": [samples[249], samples[9749]],
    }


def totals(rows):
    counts = {
        key: sum(row[key] for row in rows)
        for key in rows[0]
        if key not in {"mask", "mean", "target"}
    }
    hits = [r["target"] for r in rows if r["target"] is not None]
    counts.update(
        cases=sum(len(r["mask"]) for r in rows),
        misses=len(rows) - len(hits),
        target_mean={
            k: fmean(cost[k] for cost in hits) for k in ("calls", "trials", "seconds")
        }
        if hits
        else None,
        repeat_rate=counts["repeated"] / counts["scored"],
        duplicate_rate=counts["duplicate"] / (counts["calls"] - counts["probes"]),
    )
    counts["rate"] = counts["passes"] / counts["cases"]
    return counts


def summarize(name, runs):
    summary = {m: totals([b[m] for b in runs.values()]) for m in MODES}
    comparisons = {
        f"{new}-{old}": paired(runs, new, old)
        for old, new in combinations(("off", "fixed", "extra", "adaptive"), 2)
    }

    def useful(new, old):
        change = comparisons[f"{new}-{old}"]
        return (
            change["delta"] >= 0.05
            and change["interval"][0] > 0
            and summary[new]["lost"] <= summary[old]["lost"]
        )

    mode = "off"
    if name != "catch":
        if all(useful("adaptive", other) for other in ("off", "fixed", "extra")):
            mode = "adaptive"
        elif useful("fixed", "off"):
            mode = "fixed"

    def rank(seed):
        row = runs[seed][mode]
        return row["passes"], -row["lost"], row["mean"], -int(seed)

    choice = f"{name}/{max(runs, key=rank)}/{mode}"
    return {"choice": choice, "totals": summary, "paired": comparisons, "blocks": runs}


def audit_overlap(root, name):
    """Call only after an operator separately tests the chosen frozen policy."""
    result = read(root / "report.json")[name]
    audit = read(root / result["choice"] / "audit.json")
    group = TASKS[name].case_group or int
    reserved = set(map(group, audit["selected"]["seeds"]))
    used = set()
    for seed in result["blocks"]:
        plan = read(root / name / seed / "off" / "plan.json")
        for stage in ("development", "confirmation", "validation"):
            used.update(map(group, plan[stage]))
    return len(reserved & used)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = []
    runs = {name: {} for name in TASKS}
    for name in TASKS:
        plans, excluded = blocks(name)
        for i, (seed, plan) in enumerate(plans):
            jobs.append((args.out, name, i, seed, plan, excluded))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for name, seed, arms in pool.map(run_block, jobs):
            runs[name][str(seed)] = arms
            print(name, seed, flush=True)
    report = {name: summarize(name, runs[name]) for name in TASKS}
    records.write(args.out / "report.json", report)
    for name in TASKS:
        print("Frozen choice", args.out / report[name]["choice"])


if __name__ == "__main__":
    main()
