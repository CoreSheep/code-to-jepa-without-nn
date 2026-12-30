"""Case allocation for simulator-based policy search. No test draw during tuning."""

import random
from collections.abc import Callable, Hashable
from dataclasses import dataclass

# Outside demo seeds, the first benchmark [1_000_000, 2_001_000_000)
# and the published holdout [2_050_000_000, 2_147_483_647).
DEVELOPMENT = range(100_000, 500_000)
CONFIRMATION = range(500_000, 1_000_000)
VALIDATION = range(2_001_000_000, 2_010_000_000)
AUDIT = range(2_010_000_000, 2_050_000_000)

CaseGroup = Callable[[int], Hashable]


def _size(name, value, limit):
    if type(value) is not int or not 1 <= value <= limit:
        raise ValueError(f"{name} must be an integer in 1..{limit}")
    return value


def _sample(rng, pool, size, group, seen):
    """Optionally exclude equivalent starts even when their seed IDs differ."""
    if group is None:
        return rng.sample(pool, size)
    cases = []
    # Bound rejection sampling for finite or highly skewed scenario spaces.
    for _ in range(32):
        for seed in rng.sample(pool, max(64, size - len(cases))):
            key = group(seed)
            if key not in seen:
                seen.add(key)
                cases.append(seed)
                if len(cases) == size:
                    return cases
    raise ValueError(
        "Could not draw enough distinct scenario groups. Reduce split sizes."
    )


@dataclass(frozen=True)
class SplitPlan:
    train: tuple[int, ...]
    confirmation: tuple[tuple[int, ...], ...]
    validation: tuple[int, ...]
    test_size: int

    @classmethod
    def draw(cls, *, rounds, train_size, validation_size, test_size, seed, group=None):
        _size("rounds", rounds, 100)
        _size("train_size", train_size, 1000)
        _size("validation_size", validation_size, 1000)
        _size("test_size", test_size, 10000)
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer")
        seen = set()
        # A separate stream keeps the final validation comparison identical
        # across runs with different training budgets or numbers of proposals.
        comparison_rng = random.Random(None if seed is None else f"validation:{seed}")
        compare = _sample(comparison_rng, VALIDATION, validation_size, group, seen)
        rng = random.Random(seed)
        train = _sample(rng, DEVELOPMENT, train_size, group, seen)
        checks = _sample(rng, CONFIRMATION, validation_size * rounds, group, seen)
        batches = tuple(
            tuple(checks[i : i + validation_size])
            for i in range(0, len(checks), validation_size)
        )
        return cls(tuple(train), batches, tuple(compare), test_size)

    def data(self):
        # Keep the original plan keys for existing experiment readers.
        return {
            "development": self.train,
            "confirmation": [s for batch in self.confirmation for s in batch],
            "validation": self.validation,
            "audit_size": self.test_size,
            "rounds": len(self.confirmation),
        }


def draw_test(plan, group: CaseGroup | None):
    """Only the frozen policy may enter this stage. Never use the tuning RNG."""
    size = _size("test_size", plan["audit_size"], 10000)
    seen = set()
    for name in ("development", "confirmation", "validation"):
        for case in plan[name]:
            key = group(case) if group is not None else case
            if key in seen:
                raise ValueError("Selection cases must have distinct scenario groups")
            seen.add(key)
    return _sample(random.SystemRandom(), AUDIT, size, group, seen)
