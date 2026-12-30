"""Private, bounded recall from scored JSON drafts on one ordered training batch."""

import ast
import json
from copy import deepcopy
from dataclasses import dataclass

from .eval import Report, Trial, beats
from .strategy import (
    SCHEMA,
    Decisions,
    MemoryConfig,
    digest,
    replay,
    validate_strategies,
)

__all__ = ["SCHEMA", "Memory", "MemoryConfig", "replay", "validate_strategies"]


def _rules(policy):
    # Only scored rules reach here. Discard comments and spelling differences.
    return {
        key: ast.unparse(ast.parse(value.strip(), mode="eval"))
        for key, value in sorted(policy.items())
    }


@dataclass(frozen=True)
class _Score:
    mask: int
    mean: float

    @classmethod
    def read(cls, report):
        mask = sum(t.passed << i for i, t in enumerate(report.trials))
        return cls(mask, report.mean)

    def versus(self, other):
        return {
            "gained": (self.mask & ~other.mask).bit_count(),
            "lost": (other.mask & ~self.mask).bit_count(),
            "mean_delta": self.mean - other.mean,
        }


@dataclass(frozen=True)
class _Entry:
    round: int
    phase: str
    incumbent: str
    rules: tuple[tuple[str, str], ...]
    score: _Score


def _select(archive, strategy, current, baseline, excluded):
    best = card = source = None
    for key, entry in archive.items():
        if key in excluded:
            continue
        changes = {k: v for k, v in entry.rules if current[k] != v}
        delta = entry.score.versus(baseline)
        example = {"changes": changes, **delta, "advice": strategy["advice"]}
        rendered = json.dumps(example, allow_nan=False, separators=(",", ":"))
        if len(rendered.encode()) > 2048:
            continue
        gains, losses = delta["gained"], delta["lost"]
        rank = (
            (-gains, losses) if strategy["retrieve"] == "gains" else (-losses, -gains)
        )
        rank = (*rank, -entry.round, key)
        if best is None or rank < best:
            best, card = rank, example
            source = {
                "round": entry.round,
                "phase": entry.phase,
                "incumbent": entry.incumbent,
                "policy": key,
                "card": digest(card),
            }
    return card, source


class Memory:
    """Snapshot prompts before both waves. Only ordinary drafts enter the archive."""

    def __init__(self, names, config: MemoryConfig, rounds, initial=None):
        self._decisions = Decisions(names, config, rounds, initial)
        self._archive = {name: {} for name in names}
        self._batch = self._reference = None

    def _check(self, report):
        if self._batch != (report.task, report.seeds) or len(report.seeds) != len(
            report.trials
        ):
            raise ValueError("Memory requires the same task and ordered training cases")

    def start(self, number, current, reference: Report, history):
        plan = self._decisions
        if plan.config.mode == "off":
            return {}
        if self._reference or number != len(plan.log) + 1 or number > plan.rounds:
            raise ValueError("Start each memory round once, in order")
        if self._batch is None:
            self._batch = reference.task, reference.seeds
        self._check(reference)
        self._reference = Report(
            reference.task,
            reference.seeds,
            tuple(Trial(t.passed, t.score) for t in reference.trials),
        )
        current, baseline = _rules(current), _Score.read(reference)
        self._incumbent = digest(current)
        self._members, self._alternatives = {}, {}
        cards = {}
        for name, archive in self._archive.items():
            excluded = {self._incumbent}
            for previous in history.get(name, ())[-2:]:
                if "proposal" in previous:
                    excluded.add(digest(_rules(previous["proposal"])))
            card, source = _select(
                archive, plan.strategies[name], current, baseline, excluded
            )
            info = self._members[name] = {"example": source}
            if card:
                cards[name] = card
                if plan.config.mode == "adaptive":
                    self._alternatives[name], info["alternative"] = _select(
                        archive, plan.child(name), current, baseline, excluded
                    )
        return cards

    def finish(self, drafts, probe):
        plan = self._decisions
        if plan.config.mode == "off":
            return
        if self._reference is None:
            raise ValueError("Start memory before scoring drafts")
        proposals = {}
        for draft in drafts:
            if draft.phase not in ("proposal", "challenge"):
                continue
            self._check(draft.report)
            rules = _rules(draft.policy)
            key = digest(rules)
            self._members[draft.member].setdefault(draft.phase, []).append(key)
            if draft.phase == "proposal":
                proposals.setdefault(draft.member, draft.report)
            archive = self._archive[draft.member]
            archive.pop(key, None)
            archive[key] = _Entry(
                len(plan.log) + 1,
                draft.phase,
                self._incumbent,
                tuple(rules.items()),
                _Score.read(draft.report),
            )
            if len(archive) > 8:
                del archive[next(iter(archive))]

        def measure(name):
            report = probe(name, self._alternatives[name])
            if isinstance(report, str):
                return report
            self._check(report)
            score = _Score.read(report)

            def comparison(other):
                return {
                    "mean": other.mean,
                    **score.versus(_Score.read(other)),
                    "beats": beats(report, other),
                }

            return {
                "mean": score.mean,
                "ordinary": comparison(proposals[name]),
                "incumbent": comparison(self._reference),
            }

        plan.record(self._incumbent, self._members, measure)
        self._reference = None
        self._alternatives = {}

    def data(self):
        return deepcopy(self._decisions.data())
