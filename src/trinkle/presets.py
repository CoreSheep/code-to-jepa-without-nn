"""Transfer reviewed strategy choices, with private scenario exclusions."""

import json
import re
from pathlib import Path

from . import records
from .splits import source_groups


def _binding(task, team, mode):
    if not task.revision or task.case_group is None:
        raise ValueError("Strategy presets require a task revision and case_group")
    if mode != "json" or not team:
        raise ValueError("Strategy presets require a JSON rule team")
    memory = team.get("memory", {})
    if type(memory.get("schema")) is not int or memory["schema"] != 1:
        raise ValueError("Unsupported strategy schema")
    members = team.get("members", [])
    if not members or any(
        not isinstance(m.get("fingerprint"), str)
        or not re.fullmatch("[0-9a-f]{64}", m["fingerprint"])
        for m in members
    ):
        raise ValueError("Each preset member needs a model configuration fingerprint")
    # A fixed team can reuse a strategy learned under a different probe budget.
    settings = {k: v for k, v in memory.items() if k not in ("mode", "probe_calls")}
    return {
        "schema": memory["schema"],
        "task_revision": task.revision,
        "contract": records.task_contract(task),
        "mode": mode,
        "team_sha256": records.digest(records.serialize(team | {"memory": settings})),
    }


def _validate_strategies(names, strategies):
    if not isinstance(strategies, dict) or set(strategies) != set(names):
        raise ValueError("Preset strategies must match the team")
    for item in strategies.values():
        if (
            not isinstance(item, dict)
            or set(item) != {"advice", "retrieve"}
            or item["advice"] not in ("repair", "explore")
            or item["retrieve"] not in ("gains", "losses")
        ):
            raise ValueError("Invalid preset strategy")


def _files(task, plan, strategies):
    binding = _binding(task, plan["team"], plan["mode"])
    if (
        plan.get("task") != task.name
        or plan.get("task_revision") != task.revision
        or plan.get("contract") != binding["contract"]
    ):
        raise ValueError("Preset source task, revision or contract changed")
    _validate_strategies([m["name"] for m in plan["team"]["members"]], strategies)
    groups = records.serialize(source_groups(plan, task.case_group))
    preset = {
        **binding,
        "strategies": strategies,
        "plan_sha256": records.digest(records.serialize(plan)),
        "groups_sha256": records.digest(groups),
    }
    return {"preset.json": records.serialize(preset), "preset-groups.json": groups}


def export(task, plan, strategies, out):
    """Write at freeze. The caller pins these bytes in selection.json."""
    files = _files(task, plan, strategies)
    for name, source in files.items():
        records.write(out / name, source.decode())
    return files


def _read(task, binding, path, digest):
    out = path.parent
    raw = path.read_bytes()
    if records.digest(raw) != digest:
        raise ValueError("Preset digest mismatch")
    preset = json.loads(raw)
    if any(preset.get(k) != v for k, v in binding.items()):
        raise ValueError(
            "Preset revision, contract, mode, strategy schema or team changed"
        )
    if any((out / f).exists() for f in ("test.sqlite", "freeze.json", "audit.json")):
        raise ValueError("A tested run cannot supply a preset")

    selection = json.loads((out / "selection.json").read_bytes())
    source = (out / "plan.json").read_bytes()
    groups = (out / "preset-groups.json").read_bytes()
    for name, data, expected in (
        ("preset.json", raw, digest),
        ("plan.json", source, preset["plan_sha256"]),
        ("preset-groups.json", groups, preset["groups_sha256"]),
    ):
        if selection.get(name) != expected or records.digest(data) != expected:
            raise ValueError("Preset provenance changed after selection")

    # Rebuild all exclusions, including unused confirmation batches and
    # ancestors. Never read a score, policy, prompt or provider transcript.
    files = _files(task, json.loads(source), preset["strategies"])
    if raw != files["preset.json"] or groups != files["preset-groups.json"]:
        raise ValueError("Preset provenance changed after selection")
    return preset["strategies"], json.loads(groups)


def prepare(task, team_plan, mode, *, preset=None, digest=None, export=False):
    """Return starting strategies and immutable plan fields before drawing splits."""
    if type(export) is not bool:
        raise ValueError("export must be a boolean")
    if preset is None and digest is None and not export:
        return None, {}
    binding = _binding(task, team_plan, mode)
    options = {"export_preset": True, "lineage": []} if export else {}
    if preset is None and digest is None:
        return None, options
    if (
        not isinstance(preset, (str, Path))
        or Path(preset).name != "preset.json"
        or not isinstance(digest, str)
        or not re.fullmatch("[0-9a-f]{64}", digest)
    ):
        raise ValueError("Specify a source preset.json and its explicit SHA-256 digest")
    try:
        strategies, groups = _read(task, binding, Path(preset), digest)
    except (OSError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Missing or invalid preset provenance") from exc
    return strategies, options | {"preset_sha256": digest, "lineage": groups}
