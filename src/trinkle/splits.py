"""Case allocation for simulator-based policy search. No test draw during tuning."""

import hashlib
import json
import random
import re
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


def _canonical(value):
    """Keep tuple ordering and Python equality, including True == 1 == 1.0."""
    if type(value) is tuple:
        return [_canonical(item) for item in value]
    if type(value) is bool or (type(value) is float and value.is_integer()):
        return int(value)
    if value is None or type(value) in (str, int, float):
        return value
    raise ValueError("Persistent case_group keys must be JSON scalars or tuples")


def _is_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _groups(group, exclude):
    if exclude is None:
        return group, set()
    if group is None:
        raise ValueError("Strategy presets require a case_group function")
    if (
        not isinstance(exclude, list)
        or not all(map(_is_digest, exclude))
        or exclude != sorted(set(exclude))
    ):
        raise ValueError("Invalid preset group lineage")

    def key(seed):
        data = json.dumps(
            _canonical(group(seed)), allow_nan=False, separators=(",", ":")
        )
        return hashlib.sha256(data.encode()).hexdigest()

    return key, set(exclude)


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
    def draw(
        cls,
        *,
        rounds,
        train_size,
        validation_size,
        test_size,
        seed,
        group=None,
        exclude=None,
    ):
        _size("rounds", rounds, 100)
        _size("train_size", train_size, 1000)
        _size("validation_size", validation_size, 1000)
        _size("test_size", test_size, 10000)
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer")
        group, seen = _groups(group, exclude)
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


def _selection(plan, group):
    lineage = plan.get("lineage")
    if ("preset_sha256" in plan or lineage) and (
        not lineage or not _is_digest(plan.get("preset_sha256"))
    ):
        raise ValueError("Missing or inconsistent preset group lineage")
    group, seen = _groups(group, lineage)
    for name in ("development", "confirmation", "validation"):
        for case in plan[name]:
            key = group(case) if group is not None else case
            if key in seen:
                raise ValueError("Selection cases must have distinct scenario groups")
            seen.add(key)
    return group, seen


def source_groups(plan, group):
    """Commit every allocated split, including unused confirmation batches."""
    if (
        plan.get("export_preset") is not True
        or plan.get("lineage") is None
        or not all(plan.get(k) for k in ("development", "confirmation", "validation"))
    ):
        raise ValueError("Missing preset source plan")
    return sorted(_selection(plan, group)[1])


def _test_groups(plan, group):
    if plan.get("export_preset"):
        raise ValueError("A preset source cannot enter the test stage")
    group, seen = _selection(plan, group)
    for seed in plan.get("test_exclude", ()):
        seen.add(group(seed) if group is not None else seed)
    return group, seen


def draw_test(plan, group: CaseGroup | None):
    """Only the frozen policy may enter this stage. Never use the tuning RNG."""
    size = _size("test_size", plan["audit_size"], 10000)
    group, seen = _test_groups(plan, group)
    return _sample(random.SystemRandom(), AUDIT, size, group, seen)


def check_test(plan, group, seeds):
    """Check a reserved test against the same exclusions without drawing again."""
    group, seen = _test_groups(plan, group)
    for seed in seeds:
        key = group(seed) if group is not None else seed
        if key in seen:
            raise ValueError("Test cases must have fresh scenario groups")
        seen.add(key)
