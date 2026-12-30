"""One ordered catalog for evaluation, optimization, studio playback and replay."""

from dataclasses import dataclass
from importlib import import_module
from types import MappingProxyType

from ..eval import Task
from ._base import Simulation


@dataclass(frozen=True)
class Builtin:
    name: str
    title: str
    adapter: str
    featured: bool = True

    def simulation(self, *, reactive: bool = True) -> Simulation:
        # Keep the catalog, CLI and user-defined tasks free of simulator imports.
        return import_module(f".{self.adapter}", __name__).build(
            self, reactive=reactive
        )


_CATALOG = (
    Builtin("jepa", "Spell JEPA", "tabletop"),
    Builtin("tracking", "Restore the Letter J", "tabletop"),
    Builtin("cube", "Turn a Cube Layer", "tabletop"),
    Builtin("marker", "Place Two Pens in a Cup", "tabletop"),
    Builtin("airpods", "Dock the Earbud and Close the Case", "tabletop"),
    Builtin("penspin", "Five-Finger Pen Spin", "pen"),
    Builtin("atari", "Atari Brick Breaker", "gym"),
    Builtin("pendulum", "Balance the Inverted Pendulum", "gym", featured=False),
    Builtin("reacher", "Reach the Target", "gym", featured=False),
)
BUILTINS = MappingProxyType({item.name: item for item in _CATALOG})
GROUPS = MappingProxyType(
    {
        "all": tuple(t.name for t in _CATALOG if t.featured),
        "robots": tuple(t.name for t in _CATALOG if t.adapter in ("tabletop", "pen")),
        # Preserve the historical control-suite playback order.
        "control": tuple(
            t.name
            for t in sorted(_CATALOG, key=lambda t: t.featured)
            if t.adapter == "gym"
        ),
    }
)


def title(name: str) -> tuple[str, str]:
    item = BUILTINS[name]
    return f"{_CATALOG.index(item) + 1:02d}", item.title


def components(name: str, *, reactive: bool = True):
    """Expose the scene and baseline scoring callback to runners that need frames."""
    sim = BUILTINS[name].simulation(reactive=reactive)
    return sim.scene, sim.score


def load(name: str) -> Task:
    """Load a built-in or a trusted module:task without importing unrelated engines."""
    if ":" in name:
        module, attr = name.split(":", 1)
        task = getattr(import_module(module), attr)
        if not isinstance(task, Task):
            raise TypeError("Expected a Task instance")
        return task
    if name not in BUILTINS:
        raise ValueError(
            f"Unknown task {name}. Run 'python -m trinkle list' or use module:task"
        )
    return BUILTINS[name].simulation().task
