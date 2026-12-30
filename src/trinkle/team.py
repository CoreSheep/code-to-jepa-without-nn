"""Named policy authors. Only proposal calls run in threads."""

import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from . import records
from .strategy import SCHEMA, MemoryConfig


class TeamUnavailable(RuntimeError):
    """No proposal call succeeded in this round."""


def _call(member, prompt, retries):
    def counted():
        # Each wave schedules at most one thread per SDK member.
        retries[member.name] += 1

    try:
        if retries is not None and member.name in retries:
            return member.name, member.agent(prompt, on_retry=counted)
        return member.name, member.agent(prompt)
    except Exception:  # noqa: BLE001
        # Never pass provider exceptions, tracebacks or headers to peers or logs.
        return member.name, None


@dataclass(frozen=True)
class TeamMember:
    name: str
    agent: Callable[[str], str] = field(repr=False)
    focus: str = ""
    stateless: bool = False
    revision: str | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(
            r"[a-zA-Z0-9_-]{1,48}", self.name
        ):
            raise ValueError("Use a short member name with letters, digits, '-' or '_'")
        if not callable(self.agent):
            raise TypeError("Each team member needs a callable agent")
        if not isinstance(self.focus, str) or len(self.focus) > 1000:
            raise ValueError("Member focus must be a string of at most 1000 characters")
        if type(self.stateless) is not bool:
            raise ValueError("stateless must be a boolean")
        if self.revision is not None and (
            not isinstance(self.revision, str) or not self.revision.strip()
        ):
            raise ValueError("Provide a nonempty member revision")

    def fingerprint(self):
        """Bind transfers to configuration without storing credentials or URLs."""
        from .agents import Command, Remote
        from .sdk import SDKAgent

        if type(self.agent) in (Remote, SDKAgent):
            settings = asdict(self.agent)
        elif not self.revision:
            # Callables and local harnesses can hide state or a model default.
            return None
        elif type(self.agent) is Command:
            settings = asdict(self.agent)
        else:
            kind = type(self.agent)
            settings = {
                "module": getattr(self.agent, "__module__", kind.__module__),
                "name": getattr(self.agent, "__qualname__", kind.__qualname__),
            }
        return records.digest(records.serialize([settings, self.revision]))

    def supports_probes(self):
        from .agents import Remote
        from .sdk import SDKAgent

        return self.stateless or type(self.agent) in (Remote, SDKAgent)


@dataclass(frozen=True)
class AgentTeam:
    """Bound proposal concurrency independently of the simulator's process pool."""

    members: Sequence[TeamMember]
    parallelism: int = 4
    challenge: bool = False
    memory: MemoryConfig = field(default_factory=MemoryConfig)

    def __post_init__(self):
        if type(self.challenge) is not bool:
            raise ValueError("Team challenge must be a boolean")
        members = tuple(self.members)
        if not 2 <= len(members) <= 32 or not all(
            isinstance(m, TeamMember) for m in members
        ):
            raise ValueError("Provide 2 to 32 team members")
        if len({m.name for m in members}) != len(members):
            raise ValueError("Team member names must be unique")
        if type(self.parallelism) is not int or not 1 <= self.parallelism <= 32:
            raise ValueError("Team parallelism must be an integer in 1..32")
        if not isinstance(self.memory, MemoryConfig):
            raise TypeError("Use MemoryConfig for team memory")
        if self.memory.mode == "adaptive" and not all(
            m.supports_probes() for m in members
        ):
            raise ValueError("Adaptive probes require stateless agents")
        object.__setattr__(self, "members", members)

    def plan(self):
        plan = {
            "parallelism": self.parallelism,
            "challenge": self.challenge,
            "members": [
                {
                    "name": m.name,
                    "agent": getattr(m.agent, "label", "custom"),
                    "focus": m.focus,
                }
                for m in self.members
            ],
        }
        if self.memory.mode != "off":
            plan["memory"] = {"schema": SCHEMA, **asdict(self.memory)}
            for entry, member in zip(plan["members"], self.members, strict=True):
                entry["fingerprint"] = member.fingerprint()
        return plan

    def propose(self, prompts, *, retries=None):
        jobs = [(m, prompts[m.name]) for m in self.members if m.name in prompts]
        with ThreadPoolExecutor(max_workers=self.parallelism) as pool:
            futures = [
                pool.submit(_call, member, prompt, retries) for member, prompt in jobs
            ]
            return [future.result() for future in futures]
