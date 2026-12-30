"""Public memory behavior from team prompts to frozen test recovery."""

import json
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from examples.catch import early, late
from tests import source_env
from trinkle import (
    AgentTeam,
    MemoryConfig,
    Output,
    Task,
    TeamMember,
    Trial,
    optimize,
    run_test,
)
from trinkle.memory import replay
from trinkle.splits import DEVELOPMENT


def score(act, seed):
    value = act(x=0)["y"]
    tag = "training" if seed in DEVELOPMENT else "reserved"
    return Trial(value >= 12, value, {"stage": tag, "private": seed})


def group(seed):
    return seed // 2


task = Task(
    "increment",
    "Raise y to 12.",
    ("x",),
    {"y": Output("0", 0, 12)},
    score,
    feedback=("stage",),
    revision="v1",
    case_group=group,
)


def propose(prompt):
    context = json.loads(prompt.split("\n", 1)[1])
    old = float(context["incumbent"]["y"])
    explore = context.get("memory", {}).get("advice") == "explore"
    return json.dumps({"y": str(12 if explore else min(old + 1, 12))})


def slow(prompt):
    context = json.loads(prompt.split("\n", 1)[1])
    old = float(context["incumbent"]["y"])
    return json.dumps({"y": str(min(old + 0.25, 12))})


def team(first=propose, mode="adaptive"):
    return AgentTeam(
        [
            TeamMember("first", first, stateless=True, revision="coach-1"),
            TeamMember("second", slow, stateless=True, revision="coach-1"),
        ],
        memory=MemoryConfig(mode=mode, probe_calls=2 if mode == "adaptive" else 0),
    )


def read(out, name):
    return json.loads((out / (name + ".json")).read_text())


class MemoryLoop(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.out = self.home / "run"

    def test_only_future_rounds_get_credit_and_only_training_reaches_memory(self):
        calls = []

        def capture(prompt):
            calls.append(prompt)
            return propose(prompt)

        result = optimize(
            task, team(capture), rounds=7, seed=30, out=self.out, defer_test=True
        )
        data = read(self.out, "strategy")
        self.assertEqual((data["promotions"], data["calls"]), (1, 2))
        self.assertEqual(replay(data), data["strategies"])
        self.assertEqual(result["team"]["first"]["calls"], 7)
        self.assertEqual(len(calls), 9)
        self.assertNotIn("reserved", "".join(calls))
        self.assertNotIn("private", "".join(calls))
        for prompt in calls:
            d = json.loads(prompt.split("\n", 1)[1])
            if "memory" in d:
                self.assertEqual(
                    set(d["memory"]),
                    {"changes", "advice", "gained", "lost", "mean_delta"},
                )
                self.assertTrue(float(d["memory"]["changes"]["y"]).is_integer())
        self.assertNotIn("reserved", json.dumps(data))
        self.assertEqual(read(self.out, "round-004.policy"), {"y": "4.0"})
        self.assertEqual(read(self.out, "round-005.policy"), {"y": "5.0"})
        self.assertEqual(read(self.out, "round-006.policy"), {"y": "12"})
        self.assertEqual(result["validation"]["selected"]["passes"], 4)
        self.assertIsNone(result["test"])
        run_test(task, out=self.out)
        self.assertEqual(len(calls), 9)

    def test_probe_outage_cannot_replace_the_finalist_or_leak_provider_text(self):
        def unreliable(prompt):
            if '"advice":"explore"' in prompt:
                raise TimeoutError("SENSITIVE")
            return propose(prompt)

        result = optimize(
            task, team(unreliable), rounds=6, seed=30, out=self.out, defer_test=True
        )
        self.assertEqual(result["accepted"], 6)
        data = read(self.out, "strategy")
        self.assertEqual(data["promotions"], 0)
        self.assertGreaterEqual(data["calls"], 1)
        self.assertNotIn("SENSITIVE", str(data))

    def test_disabled_team_is_identical_and_no_python_or_stateful_probes(self):
        members = [TeamMember("a", early), TeamMember("b", late)]
        with self.assertRaises(ValueError):
            AgentTeam(members, memory=MemoryConfig(mode="adaptive", probe_calls=2))
        with self.assertRaisesRegex(ValueError, "JSON"):
            optimize(task, team(), python=True, out=self.out)
        self.assertFalse(self.out.exists())
        for i, options in enumerate(({}, {"memory": MemoryConfig()})):
            path = self.home / str(i)
            optimize(
                "examples.catch:task",
                AgentTeam(members, challenge=True, **options),
                out=path,
                seed=15,
                defer_test=True,
            )
            self.assertFalse((path / "strategy.json").exists())
            self.assertNotIn("memory", read(path, "plan")["team"])
        for name in ("plan.json", "events.jsonl", "selection.json"):
            self.assertEqual(
                (self.home / "0" / name).read_bytes(),
                (self.home / "1" / name).read_bytes(),
            )

    def test_export_is_training_only_and_reuse_checks_lineage_on_resume(self):
        source = self.home / "source"
        with self.assertRaises(ValueError):
            optimize(task, team(), out=source, export_preset=True)
        optimize(
            task,
            team(),
            out=source,
            seed=5,
            rounds=7,
            export_preset=True,
            defer_test=True,
        )
        with self.assertRaises(ValueError):
            run_test(task, out=source)
        self.assertFalse((source / "test.sqlite").exists())
        args = {
            "preset": source / "preset.json",
            "preset_sha256": read(source, "selection")["preset.json"],
            "seed": 5,
            "rounds": 7,
            "defer_test": True,
        }
        with self.assertRaises(ValueError):
            optimize(replace(task, revision="v2"), team(), out=self.out, **args)
        with self.assertRaises(ValueError):
            optimize(task, team(slow), out=self.out, **args)
        optimize(task, team(mode="fixed"), out=self.out, **args)
        cold = self.home / "cold"
        optimize(task, team(mode="fixed"), out=cold, cold_start=True, **args)
        self.assertNotEqual(
            read(cold, "strategy")["strategies"],
            read(self.out, "strategy")["strategies"],
        )
        # The imported advice takes effect as soon as the first old draft is eligible.
        self.assertEqual(read(self.out, "round-004.policy"), {"y": "12"})
        self.assertEqual(read(cold, "round-004.policy"), {"y": "4.0"})
        for stage in ("development", "confirmation", "validation"):
            self.assertEqual(read(self.out, "plan")[stage], read(cold, "plan")[stage])

        def stop(act, seed):
            raise InterruptedError

        with self.assertRaises(InterruptedError):
            run_test(replace(task, run=stop), out=self.out)
        original = (self.out / "strategy.json").read_bytes()
        (self.out / "strategy.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "strategy"):
            run_test(task, out=self.out, resume=True)
        (self.out / "strategy.json").write_bytes(original)
        with patch("trinkle.loop.draw_test", side_effect=AssertionError):
            run_test(task, out=self.out, resume=True)
        groups = set()
        for folder in (source, self.out):
            plan = read(folder, "plan")
            for stage in ("development", "confirmation", "validation"):
                for case in plan[stage]:
                    self.assertNotIn(group(case), groups)
                    groups.add(group(case))
        for case in read(self.out, "freeze")["seeds"]:
            self.assertNotIn(group(case), groups)

    def test_parallel_scoring_and_challenges_keep_the_same_snapshot(self):
        def run(workers):
            path = self.home / str(workers)
            optimize(
                "tests.test_memory_loop:task",
                replace(team(), challenge=True),
                rounds=7,
                seed=30,
                out=path,
                defer_test=True,
                workers=workers,
            )
            return tuple(
                (path / name).read_bytes()
                for name in (
                    "strategy.json",
                    "events.jsonl",
                    "validation.json",
                    "selection.json",
                )
            )

        serial = run(1)
        self.assertEqual(serial, run(2))
        self.assertEqual(json.loads(serial[0])["promotions"], 1)
        # Once the target is solved both edits are no-ops, so there is no peer.
        counts = [
            len(json.loads(event)["attempts"]) for event in serial[1].splitlines()
        ]
        self.assertEqual(counts, [4] * 6 + [2])

    def test_invalid_probe_never_changes_the_ordinary_contest(self):
        def invalid(prompt):
            if '"advice":"explore"' in prompt:
                return '{"y":"1 / 0"}'
            return propose(prompt)

        for mode in ("adaptive", "fixed"):
            optimize(
                task,
                team(invalid, mode),
                rounds=6,
                seed=30,
                out=self.home / mode,
                defer_test=True,
            )
        self.assertIn(
            "invalid",
            [r["status"] for r in read(self.home / "adaptive", "strategy")["rounds"]],
        )
        self.assertEqual(
            (self.home / "adaptive/events.jsonl").read_bytes(),
            (self.home / "fixed/events.jsonl").read_bytes(),
        )

    def test_native_sdk_retry_is_separate_from_logical_probe_calls(self):
        from trinkle.sdk import SDKAgent

        sdk = SDKAgent("openai-sdk", "offline", 1, 200, retries=1)
        contexts = []

        async def answer(prompt, key):
            if '"advice":"explore"' in prompt:
                contexts.append(prompt)
                if len(contexts) == 1:
                    raise TimeoutError
            return propose(prompt)

        with (
            patch("trinkle.sdk._credential", return_value="offline-test"),
            patch.object(SDKAgent, "_propose", side_effect=answer),
            patch("trinkle.sdk.sleep"),
            self.assertLogs("trinkle.sdk"),
        ):
            result = optimize(
                task, team(sdk), rounds=6, seed=30, out=self.out, defer_test=True
            )
        self.assertEqual(contexts[0], contexts[1])
        self.assertEqual(result["sdk_retries"], {"first": 1})
        self.assertEqual(result["memory"]["calls"], 2)
        self.assertEqual(result["memory"]["promotions"], 1)
        self.assertEqual(result["team"]["first"]["calls"], 6)

    def test_offline_example_promotes_and_replays_both_authors(self):
        from trinkle.__main__ import agent_for, parser

        args = parser().parse_args(
            ["optimize", "examples.recall:task", "--team", "examples/recall-team.json"]
        )
        result = optimize(
            args.task,
            agent_for(args),
            rounds=12,
            seed=15,
            out=self.out,
            train_size=16,
            validation_size=16,
            defer_test=True,
            export_preset=True,
        )
        self.assertEqual(result["memory"]["promotions"], 2)
        self.assertEqual(result["memory"]["calls"], 4)
        strategies = replay(read(self.out, "strategy"))
        self.assertEqual(strategies, read(self.out, "preset")["strategies"])
        self.assertEqual(
            [s["advice"] for s in strategies.values()], ["explore", "explore"]
        )

    def test_cli_team_exports_and_loads_reviewed_preset(self):
        config = self.home / "team.json"
        config.write_text(
            json.dumps(
                {
                    "memory": {"mode": "adaptive", "probe_calls": 2},
                    "members": [
                        {
                            "name": name,
                            "agent": "tests.test_memory_loop:" + name,
                            "revision": "v1",
                            "stateless": True,
                        }
                        for name in ("propose", "slow")
                    ],
                }
            )
        )
        command = [
            sys.executable,
            "-S",
            "-m",
            "trinkle",
            "optimize",
            "tests.test_memory_loop:task",
            "--team",
            str(config),
            "--rounds",
            "7",
            "--seed",
            "10",
            "--defer-test",
        ]

        def cli(out, *opts):
            return subprocess.check_output(
                [*command, "--out", str(out), *opts], env=source_env(), text=True
            )

        cli(self.out, "--export-preset")
        digest = read(self.out, "selection")["preset.json"]
        target = self.home / "target"
        cli(
            target, "--preset", str(self.out / "preset.json"), "--preset-sha256", digest
        )
        self.assertEqual(read(target, "plan")["preset_sha256"], digest)
