"""One team-wide experiment at a time. Decisions depend only on recorded inputs."""

import re
from dataclasses import dataclass

from . import records
from .eval import improves

SCHEMA = 1
_CHOICES = {"retrieve": ("gains", "losses"), "advice": ("repair", "explore")}


@dataclass(frozen=True)
class MemoryConfig:
    mode: str = "off"
    probe_calls: int = 0

    def __post_init__(self):
        if self.mode not in ("off", "fixed", "adaptive"):
            raise ValueError("Memory mode must be off, fixed or adaptive")
        if type(self.probe_calls) is not int:
            raise ValueError("probe_calls must be an integer")
        if self.mode == "adaptive":
            if self.probe_calls < 2:
                raise ValueError("Adaptive memory requires at least two probe_calls")
        elif self.probe_calls:
            raise ValueError("Only adaptive memory can use probe_calls")


def validate_strategies(names, initial):
    if not isinstance(initial, dict) or set(initial) != set(names):
        raise ValueError("Provide one strategy for each team member")
    for strategy in initial.values():
        if (
            not isinstance(strategy, dict)
            or strategy.keys() != _CHOICES.keys()
            or any(strategy[k] not in choices for k, choices in _CHOICES.items())
        ):
            raise ValueError("Invalid memory strategy")
    return {name: dict(initial[name]) for name in names}


def digest(value):
    return records.digest(records.serialize(value))


class Decisions:
    """Live and offline selection share the same rotation, budget and credit rule."""

    def __init__(self, names, config, rounds, initial):
        self.names, self.config, self.rounds = tuple(names), config, rounds
        if not names or len(set(names)) != len(names):
            raise ValueError("Provide unique memory authors")
        if initial is None:
            initial = {n: {k: v[0] for k, v in _CHOICES.items()} for n in names}
        self.strategies = validate_strategies(names, initial)
        self.versions = []
        self.current = {}
        for name in names:
            self._install(name, self.strategies[name])
        self.fields = dict.fromkeys(names, "advice")
        self.order = self.names
        self.pending = None
        self.log = []
        self.calls = 0

    def _install(self, name, strategy):
        parent = self.current.get(name)
        version = {
            "member": name,
            "version": parent["version"] + 1 if parent else 0,
            "parent": parent["digest"] if parent else None,
            "strategy": strategy,
        }
        version["digest"] = digest(version)
        self.versions.append(version)
        self.current[name] = version
        self.strategies[name] = strategy

    def child(self, name):
        strategy, field = self.strategies[name], self.fields[name]
        a, b = _CHOICES[field]
        return strategy | {field: b if strategy[field] == a else a}

    def record(self, incumbent, members, measure):
        row = {
            "round": len(self.log) + 1,
            "incumbent": incumbent,
            "members": members,
            "status": "skipped",
        }
        eligible = [
            n for n in self.order if members[n]["example"] and "proposal" in members[n]
        ]
        row["opportunity"] = bool(eligible)
        row["reason"] = self._decide(row, eligible, measure)
        row["calls"] = int(row["status"] != "skipped")
        self.calls += row["calls"]
        self.log.append(row)

    def _decide(self, row, eligible, measure):
        if self.config.mode != "adaptive":
            return self.config.mode
        if self.pending:
            name, _ = self.pending
        elif eligible:
            name = eligible[0]
        else:
            return "no_eligible_proposal"

        field = self.fields[name]
        row.update(member=name, field=field, parent=self.current[name]["digest"])
        remaining = 1 if self.pending else 2
        if self.rounds - row["round"] < remaining:
            return "insufficient_rounds"
        if self.config.probe_calls - self.calls < remaining:
            return "insufficient_budget"

        reason = self._compare(name, row, measure) if name in eligible else "expired"
        if reason == "first_win":
            self.pending = name, row["context"]
        else:
            self.pending = None
            self.fields[name] = "retrieve" if field == "advice" else "advice"
            i = self.names.index(name) + 1
            self.order = self.names[i:] + self.names[:i]
        return reason

    def _compare(self, name, row, measure):
        info = row["members"][name]
        parent, child = info["example"], info["alternative"]
        if not child or child["card"] == parent["card"]:
            return "identical_prompt" if child else "no_alternative"
        # Exclude round, source metadata, history and confirmation decisions.
        context = digest([row["incumbent"], parent["card"], child["card"]])
        row["context"] = context
        if self.pending and self.pending[1] == context:
            return "repeated_context"
        outcome = measure(name)
        if isinstance(outcome, str):
            if outcome not in ("invalid", "error"):
                raise ValueError("Unknown probe outcome")
            row["status"] = outcome
            return outcome
        row.update(status="scored", probe=outcome)
        if not (outcome["ordinary"]["beats"] and outcome["incumbent"]["beats"]):
            return "no_win"
        if not self.pending:
            return "first_win"
        self._install(name, self.child(name))
        return "promoted"

    def data(self):
        return {
            "schema": SCHEMA,
            "mode": self.config.mode,
            "probe_calls": self.config.probe_calls,
            "planned_rounds": self.rounds,
            "members": list(self.names),
            "versions": self.versions,
            "rounds": self.log,
            "strategies": self.strategies,
            "calls": self.calls,
            "scored": sum(r["status"] == "scored" for r in self.log),
            "opportunities": sum(r["opportunity"] for r in self.log),
            "skips": len(self.log) - self.calls,
            "promotions": len(self.versions) - len(self.names),
        }


def _outcome(row):
    if row["status"] in ("error", "invalid"):
        return row["status"]
    raw = row["probe"]
    mean = raw["mean"]
    result = {"mean": mean}
    for side in ("ordinary", "incumbent"):
        pair = raw[side]
        gained, lost, old = pair["gained"], pair["lost"], pair["mean"]
        if any(type(n) is not int or n < 0 for n in (gained, lost)) or any(
            type(n) is not float for n in (mean, old)
        ):
            raise ValueError("Invalid paired counts")
        result[side] = {
            "mean": old,
            "gained": gained,
            "lost": lost,
            "mean_delta": mean - old,
            "beats": improves(gained, lost, mean, old),
        }
    return result


def _check_sources(row, decisions):
    def check_digest(value):
        if not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError("Invalid policy or example digest")

    check_digest(row["incumbent"])
    if set(row["members"]) != set(decisions.names):
        raise ValueError("Strategy members changed")
    for name, info in row["members"].items():
        fields = {"example"}
        if info["example"] and decisions.config.mode == "adaptive":
            fields.add("alternative")
        for field in fields:
            source = info[field]
            if source is None:
                continue
            check_digest(source["card"])
            prior = decisions.log[source["round"] - 1]
            if (
                source.keys() != {"card", "policy", "round", "phase", "incumbent"}
                or source["phase"] not in ("proposal", "challenge")
                or prior["round"] != source["round"]
                or prior["incumbent"] != source["incumbent"]
                or source["policy"] not in prior["members"][name][source["phase"]]
                or source["policy"] == row["incumbent"]
            ):
                raise ValueError("Invalid training example source")
        if info.keys() - fields - {"proposal", "challenge"}:
            raise ValueError("Unexpected strategy fields")
        for phase in info.keys() - fields:
            if not isinstance(info[phase], list) or not info[phase]:
                raise ValueError("Invalid training drafts")
            for key in info[phase]:
                check_digest(key)


def replay(data):
    """Check the frozen decision log without running authors or simulations."""
    try:
        names = tuple(data["members"])
        config = MemoryConfig(data["mode"], data["probe_calls"])
        initial = {v["member"]: v["strategy"] for v in data["versions"][: len(names)]}
        decisions = Decisions(names, config, len(data["rounds"]), initial)
        for row in data["rounds"]:
            _check_sources(row, decisions)
            decisions.record(
                row["incumbent"], row["members"], lambda _, row=row: _outcome(row)
            )
        if records.serialize(decisions.data()) != records.serialize(data):
            raise ValueError("Inconsistent strategy decisions")
        return decisions.strategies
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed strategy record") from exc
