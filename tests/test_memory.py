"""Private training evidence and strategy decisions, without agents or a simulator."""

import json
import unittest
from dataclasses import FrozenInstanceError, replace

from trinkle import Report, Trial
from trinkle.memory import Memory, MemoryConfig, replay, validate_strategies
from trinkle.search import _Draft


def report(mask=1, score=0):
    return Report(
        "task",
        (890123, 890124, 890125, 890126),
        tuple(
            Trial(bool(mask & (1 << i)), score, {"secret": "private-metric"})
            for i in range(4)
        ),
    )


def rule(value):
    return {"y": str(value), "z": "x"}


def draft(value, mask=1, score=0, name="a", phase="proposal"):
    return _Draft(name, phase, rule(value), report(mask, score))


def unexpected(*args):
    raise AssertionError("Unexpected probe")


def run(memory, number, drafts, probe=unexpected, history=None):
    cards = memory.start(number, rule(0), report(), history or {})
    memory.finish(drafts, probe)
    return cards


class PrivateRecall(unittest.TestCase):
    def test_strict_settings_and_presets(self):
        self.assertEqual(MemoryConfig().mode, "off")
        with self.assertRaises(FrozenInstanceError):
            MemoryConfig().probe_calls = 2
        for mode, calls in (
            ("other", 0),
            ("off", 2),
            ("fixed", -1),
            ("adaptive", 0),
            ("adaptive", 1),
            ("adaptive", 2.0),
            ("off", False),
        ):
            with self.subTest(mode=mode, calls=calls), self.assertRaises(ValueError):
                MemoryConfig(mode, calls)
        valid = {"retrieve": "losses", "advice": "explore"}
        for bad in (
            None,
            {},
            {"b": valid},
            {"a": valid | {"text": "note"}},
            {"a": valid | {"advice": "anything"}},
            {"a": ["gains"]},
        ):
            with self.assertRaises(ValueError):
                validate_strategies(("a",), bad)
        m = Memory(("a",), MemoryConfig("fixed"), 2, {"a": valid})
        valid["advice"] = "repair"
        run(m, 1, [draft(1, 7), draft(2, 2, phase="challenge")])
        card = run(m, 2, [])["a"]
        self.assertEqual((card["changes"], card["advice"]), ({"y": "2"}, "explore"))
        self.assertEqual(replay(m.data()), m.data()["strategies"])

    def test_recall_is_private_canonical_and_relative_to_the_new_incumbent(self):
        memory = Memory(("a", "b"), MemoryConfig("fixed"), 4)
        edit = draft(" (x+1) # private-note", 6, 4)
        self.assertEqual(run(memory, 1, [edit, draft(99, 15, phase="probe")]), {})
        edit.policy["y"] = "999"
        card = run(memory, 2, [])
        self.assertEqual(
            card,
            {
                "a": {
                    "changes": {"y": "x + 1"},
                    "gained": 2,
                    "lost": 1,
                    "mean_delta": 4.0,
                    "advice": "repair",
                }
            },
        )
        hidden = {"a": [{"proposal": rule("x + 1"), "decision": "accept"}]}
        self.assertEqual(run(memory, 3, [], history=hidden), {})
        new = memory.start(4, rule(7), report(15, 5), {})
        memory.finish([], unexpected)
        self.assertEqual(
            new,
            {
                "a": {
                    "changes": {"y": "x + 1"},
                    "gained": 0,
                    "lost": 2,
                    "mean_delta": -1.0,
                    "advice": "repair",
                }
            },
        )
        data = memory.data()
        self.assertEqual(replay(data), data["strategies"])
        for marker in ("private-", "secret", "accept", "mask", "seeds"):
            self.assertNotIn(marker, json.dumps([card, new, data]))

    def test_last_two_ordinary_entries_and_current_rules_are_excluded(self):
        memory = Memory(("a",), MemoryConfig("fixed"), 5)
        history = {"a": []}
        for i in (1, 2, 3):
            self.assertEqual(run(memory, i, [draft(i)], history=history), {})
            history["a"].append({"proposal": rule(i)})
        self.assertEqual(
            run(memory, 4, [], history=history)["a"]["changes"], {"y": "1"}
        )
        self.assertEqual(memory.start(5, rule("(1)"), report(), history), {})
        memory.finish([], unexpected)

    def test_refresh_then_evict_the_oldest_of_eight_distinct_rules(self):
        memory = Memory(("a",), MemoryConfig("fixed"), 12)
        for i in range(1, 9):
            run(memory, i, [draft(i, 15 if i == 1 else 7 if i == 2 else 1)])
        run(memory, 9, [draft(" (1) ", 15)])
        run(memory, 10, [draft(9)])
        self.assertEqual(run(memory, 11, [])["a"]["changes"], {"y": "1"})
        history = {"a": [{"proposal": rule(1)}]}
        self.assertEqual(
            run(memory, 12, [], history=history)["a"]["changes"], {"y": "9"}
        )
        replay(memory.data())

    def test_oversized_example_is_skipped_whole(self):
        memory = Memory(("a",), MemoryConfig("fixed"), 2)
        current = {f"x{i}": "0" for i in range(24)}
        large = dict.fromkeys(current, "+".join(["1"] * 30))
        memory.start(1, current, report(), {})
        memory.finish(
            [
                _Draft("a", "proposal", large, report(15)),
                _Draft("a", "challenge", current | {"x1": "1"}, report(3)),
            ],
            unexpected,
        )
        card = memory.start(2, current, report(), {})["a"]
        self.assertEqual(card["changes"], {"x1": "1"})
        memory.finish([], unexpected)

    def test_control_can_spend_an_extra_ordinary_call_in_the_same_wave(self):
        memory = Memory(("a",), MemoryConfig("fixed"), 2)
        run(memory, 1, [draft(1, 7), draft(2)])
        self.assertEqual(run(memory, 2, [])["a"]["changes"], {"y": "1"})
        replay(memory.data())

    def test_exact_batch_and_single_write_per_round(self):
        memory = Memory(("a",), MemoryConfig("fixed"), 2)
        run(memory, 1, [draft(1)])
        with self.assertRaises(ValueError):
            memory.finish([], unexpected)
        for change in (
            {"task": "other"},
            {"seeds": report().seeds[::-1]},
            {"trials": ()},
        ):
            with self.assertRaises(ValueError):
                memory.start(2, rule(0), replace(report(), **change), {})
        memory.start(2, rule(0), report(), {})
        with self.assertRaises(ValueError):
            memory.finish(
                [replace(draft(2), report=replace(report(), task="other"))], unexpected
            )


class StrategyExperiments(unittest.TestCase):
    def two_generations(self):
        memory = Memory(("a",), MemoryConfig("adaptive", 4), 6)
        sent = []

        def probe(name, card):
            sent.append((name, card["advice"], card["changes"]["y"]))
            return report(15)

        run(memory, 1, [draft(1, 7), draft(2, 2, phase="challenge")])
        for number in range(2, 7):
            cards = run(memory, number, [draft(number + 1, 7)], probe)
            self.assertEqual(
                cards["a"]["advice"], "repair" if number < 4 else "explore"
            )
        self.assertEqual(cards["a"]["changes"], {"y": "2"})
        self.assertEqual(
            sent,
            [
                ("a", "explore", "1"),
                ("a", "explore", "3"),
                ("a", "explore", "2"),
                ("a", "explore", "2"),
            ],
        )
        return json.loads(json.dumps(memory.data(), sort_keys=True))

    def test_two_generations_replay_without_calls_or_masks(self):
        data = self.two_generations()
        self.assertEqual(data["promotions"], 2)
        self.assertEqual(data["calls"], 4)
        self.assertEqual(data["scored"], 4)
        self.assertEqual(data["opportunities"], 5)
        self.assertEqual(data["skips"], 2)
        self.assertEqual(
            [r["reason"] for r in data["rounds"]],
            [
                "no_eligible_proposal",
                "first_win",
                "promoted",
                "first_win",
                "promoted",
                "insufficient_rounds",
            ],
        )
        versions = data["versions"]
        self.assertEqual([v["version"] for v in versions], [0, 1, 2])
        self.assertEqual(
            [v["parent"] for v in versions],
            [None, versions[0]["digest"], versions[1]["digest"]],
        )
        self.assertEqual(
            replay(data), {"a": {"advice": "explore", "retrieve": "losses"}}
        )
        self.assertNotIn("private-metric", json.dumps(data))

    def test_offline_replay_rejects_changes_to_evidence_and_decisions(self):
        data = self.two_generations()
        pair = data["rounds"][1]["probe"]["incumbent"]
        example = data["rounds"][1]["members"]["a"]["example"]
        for item, field, wrong in (
            (data, "calls", 1),
            (data, "promotions", True),
            (pair, "lost", 1),
            (pair, "beats", False),
            (pair, "mean_delta", 2),
            (example, "round", 2),
            (example, "policy", "a" * 64),
            (data["versions"][1], "parent", None),
            (data["rounds"][2], "context", "b" * 64),
        ):
            old, item[field] = item[field], wrong
            with self.subTest(field=field), self.assertRaises(ValueError):
                replay(data)
            item[field] = old

    def test_repeated_context_missing_author_or_identical_prompt_costs_nothing(self):
        for second, reason in (([draft(1)], "repeated_context"), ([], "expired")):
            memory = Memory(("a",), MemoryConfig("adaptive", 4), 6)
            run(memory, 1, [draft(1)])
            run(memory, 2, [draft(1)], lambda *_: report(15))
            run(memory, 3, second, history={"a": [{"decision": "different"}]})
            run(memory, 4, [draft(1)])
            run(memory, 5, [draft(1)])
            run(memory, 6, [draft(1)])
            data = memory.data()
            self.assertEqual(data["calls"], 1)
            self.assertEqual(data["promotions"], 0)
            self.assertEqual(data["rounds"][2]["reason"], reason)
            self.assertEqual(data["rounds"][3]["reason"], "identical_prompt")
            replay(data)

    def test_regression_against_either_reference_or_tie_keeps_parent(self):
        for ordinary, candidate, expected in (
            (draft(2, 2), report(13, 100), (False, True)),
            (draft(2, 2), report(14, 100), (True, False)),
            (draft(2, 1), report(1, 1e-8), (False, False)),
        ):
            memory = Memory(("a",), MemoryConfig("adaptive", 2), 4)
            run(memory, 1, [draft(1)])
            run(memory, 2, [ordinary], lambda *_, result=candidate: result)
            run(memory, 3, [draft(3)])
            run(memory, 4, [draft(4)])
            data = memory.data()
            evidence = data["rounds"][1]["probe"]
            self.assertEqual(
                tuple(evidence[k]["beats"] for k in ("ordinary", "incumbent")), expected
            )
            self.assertEqual(data["rounds"][1]["reason"], "no_win")
            self.assertEqual(data["promotions"], 0)
            replay(data)

    def test_failed_calls_rotate_authors_and_respect_full_pair_budget(self):
        memory = Memory(("a", "b"), MemoryConfig("adaptive", 3), 7)
        calls = []

        def probe(name, card):
            calls.append(name)
            return "invalid" if name == "a" else "error"

        for i in range(1, 8):
            run(memory, i, [draft(i), draft(i + 10, name="b")], probe)
        self.assertEqual(calls, ["a", "b"])
        data = memory.data()
        self.assertEqual((data["calls"], data["scored"], data["promotions"]), (2, 0, 0))
        self.assertEqual(
            [r["reason"] for r in data["rounds"][1:4]],
            ["invalid", "error", "insufficient_budget"],
        )
        self.assertEqual(data["rounds"][3]["field"], "retrieve")
        replay(data)

    def test_no_probe_for_challenge_only_and_simulator_errors_propagate(self):
        memory = Memory(("a",), MemoryConfig("adaptive", 2), 5)
        run(memory, 1, [draft(1)])
        run(memory, 2, [draft(2, phase="challenge")])

        def broken(*args):
            raise RuntimeError("simulation interrupted")

        with self.assertRaisesRegex(RuntimeError, "simulation"):
            run(memory, 3, [draft(3)], broken)
