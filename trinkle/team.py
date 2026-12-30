"""Named policy authors. Only proposal calls run in threads."""

import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field


class TeamUnavailable(RuntimeError):
    """No proposal call succeeded in this round."""


def _call(member, prompt):
    try:
        return member.name, member.agent(prompt)
    except Exception:  # noqa: BLE001
        # Never pass provider exceptions, tracebacks or headers to peers or logs.
        return member.name, None


@dataclass(frozen=True)
class TeamMember:
    name: str
    agent: Callable[[str], str] = field(repr=False)
    focus: str = ""

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(
            r"[a-zA-Z0-9_-]{1,48}", self.name
        ):
            raise ValueError("Use a short member name with letters, digits, '-' or '_'")
        if not callable(self.agent):
            raise TypeError("Each team member needs a callable agent")
        if not isinstance(self.focus, str) or len(self.focus) > 1000:
            raise ValueError("Member focus must be a string of at most 1000 characters")


@dataclass(frozen=True)
class AgentTeam:
    """Bound proposal concurrency independently of the simulator's process pool."""

    members: Sequence[TeamMember]
    parallelism: int = 4
    challenge: bool = False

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
        object.__setattr__(self, "members", members)

    def plan(self):
        return {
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

    def propose(self, prompts):
        jobs = [(m, prompts[m.name]) for m in self.members if m.name in prompts]
        with ThreadPoolExecutor(max_workers=self.parallelism) as pool:
            futures = [pool.submit(_call, member, prompt) for member, prompt in jobs]
            return [future.result() for future in futures]
