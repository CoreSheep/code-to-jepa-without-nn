"""Cross-run strategy transfer on Drift. See transfer-protocol.md."""

import argparse
import json
from itertools import count
from pathlib import Path

from trinkle import records
from trinkle.splits import SplitPlan, source_groups

from . import memory_ablation as bench


def allocations():
    """Lock all source and destination starts before scoring any policy."""
    _, excluded = bench.blocks("drift")
    seen = set(map(bench.world, excluded))
    train, val = bench.SIZES["drift"]
    seeds = count(3001)

    def allocate(lineage):
        for seed in seeds:
            split = SplitPlan.draw(
                rounds=bench.ROUNDS,
                train_size=train,
                validation_size=val,
                test_size=64,
                seed=seed,
                group=bench.world,
                exclude=lineage,
            )
            if not seen.isdisjoint(map(bench.world, split.validation)):
                continue
            plan = json.loads(json.dumps(split.data()))
            for stage in ("development", "confirmation", "validation"):
                seen.update(map(bench.world, plan[stage]))
            return seed, plan

    pairs = []
    for _ in range(bench.BLOCKS):
        source = allocate([])
        lineage = source_groups(
            dict(source[1], export_preset=True, lineage=[]), bench.world
        )
        pairs.append((source, allocate(lineage)))
    return pairs


def compare(root):
    root.mkdir(parents=True, exist_ok=False)
    runs = {}
    changed = 0
    for i, (src, dst) in enumerate(allocations()):
        folder = root / str(src[0])
        source = folder / "source"
        arms = runs[str(src[0])] = {}
        arms["source"] = bench.measure(
            "drift", "adaptive", source, *src, (), export_preset=True
        )
        digest = bench.read(source / "selection.json")["preset.json"]
        for mode in ("warm", "cold") if i % 2 else ("cold", "warm"):
            row = bench.measure(
                "drift",
                "fixed",
                folder / mode,
                *dst,
                (),
                preset=source / "preset.json",
                preset_sha256=digest,
                cold_start=mode == "cold",
            )
            if row["calls"] != 24 or row["trials"] > 2864 or row["probes"]:
                raise ValueError("Unexpected transfer cost")
            arms[mode] = row
        strategies = [
            bench.read(folder / arm / "strategy.json")["strategies"]
            for arm in ("warm", "cold")
        ]
        if strategies[0] != bench.read(source / "preset.json")["strategies"]:
            raise ValueError("Imported strategies differ from the frozen source")
        changed += strategies[0] != strategies[1]
    report = {
        "changed": changed,
        "paired": bench.paired(runs, "warm", "cold"),
        "totals": {
            m: bench.totals([b[m] for b in runs.values()])
            for m in ("source", "cold", "warm")
        },
        "blocks": runs,
    }
    records.write(root / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    result = compare(parser.parse_args().out)
    print("Changed presets", result["changed"], "Warm vs. cold", result["paired"])
