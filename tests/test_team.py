"""Public multi-agent behavior using only local controllers and simulators."""

import json
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.catch import task
from trinkle import AgentTeam, TeamMember, optimize

EXACT = '{"target":"x + speed * seconds"}'
HALF = '{"target":"x + speed * seconds / 2"}'


class TeamOptimization(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory())) / "run"

    def test_simultaneous_proposals_share_an_incumbent_and_compete_on_training(self):
        barrier = threading.Barrier(2, timeout=5)
        prompts = {}

        def player(name, answer):
            def propose(prompt):
                prompts[name] = json.loads(prompt.split("\n", 1)[1])
                barrier.wait()
                return answer

            return TeamMember(name, propose, focus=f"Try {name}")

        team = AgentTeam([player("half", HALF), player("full", EXACT)])
        result = optimize(task, team, out=self.out, rounds=1, seed=15, test_size=12)
        self.assertEqual(result["decisions"], ["accept"])
        self.assertEqual(result["test"]["selected"]["passes"], 12)
        self.assertEqual(
            json.loads((self.out / "best.json").read_text()), json.loads(EXACT)
        )
        self.assertEqual(prompts["full"]["feedback"], prompts["half"]["feedback"])
        for name, context in prompts.items():
            self.assertEqual(context["incumbent"], task.baseline())
            self.assertEqual(context["focus"], f"Try {name}")
        event = json.loads((self.out / "events.jsonl").read_text())
        self.assertEqual(event["finalist"], "full")
        self.assertEqual([a["member"] for a in event["attempts"]], ["half", "full"])

    def test_challengers_see_only_one_scored_peer_and_can_win(self):
        received = {"one": [], "two": []}

        def player(name, draft, reply):
            def propose(prompt):
                data = json.loads(prompt.split("\n", 1)[1])
                received[name].append(data)
                return reply if "challenge" in data else draft

            return TeamMember(name, propose)

        quarter = '{"target":"x + speed * seconds / 4"}'
        team = AgentTeam(
            [player("one", HALF, EXACT), player("two", quarter, HALF)], challenge=True
        )
        result = optimize(task, team, out=self.out, rounds=1, seed=17, defer_test=True)
        self.assertIsNone(result["test"])
        for name, peer in [("one", quarter), ("two", HALF)]:
            first, second = received[name]
            self.assertNotIn("challenge", first)
            self.assertEqual(second["challenge"]["policy"], json.loads(peer))
            self.assertIn("examples", second["challenge"]["feedback"])
            self.assertEqual(second["incumbent"], first["incumbent"])
            self.assertNotIn("seeds", json.dumps(second))
        event = json.loads((self.out / "events.jsonl").read_text())
        self.assertEqual((event["finalist"], event["phase"]), ("one", "challenge"))
        self.assertEqual(event["attempts"][-1]["status"], "duplicate")
        self.assertEqual(result["decisions"], ["accept"])
        self.assertEqual(
            json.loads((self.out / "best.json").read_text()), json.loads(EXACT)
        )

    def test_bad_member_does_not_hide_a_working_policy_or_leak_provider_errors(self):
        def failed(prompt):
            raise TimeoutError("private-provider-response")

        team = AgentTeam(
            [
                TeamMember("down", failed),
                TeamMember("bad", lambda _: "invalid-secret-response"),
                TeamMember("illegal", lambda _: '{"target":"seed"}'),
                TeamMember("good", lambda _: EXACT),
            ]
        )
        result = optimize(task, team, out=self.out, rounds=1, seed=7)
        self.assertEqual(result["accepted"], 1)
        event = json.loads((self.out / "events.jsonl").read_text())
        self.assertEqual(
            [row["status"] for row in event["attempts"]],
            ["error", "invalid", "invalid", "scored"],
        )
        for f in self.out.iterdir():
            self.assertNotIn(b"private-provider-response", f.read_bytes())
            self.assertNotIn(b"invalid-secret-response", f.read_bytes())

    def test_no_transport_response_stops_without_opening_a_test(self):
        def failed(_):
            raise RuntimeError("sensitive provider text")

        with self.assertRaisesRegex(RuntimeError, "All team members failed"):
            optimize(
                task,
                AgentTeam([TeamMember("x", failed), TeamMember("y", failed)]),
                out=self.out,
                rounds=1,
            )
        self.assertFalse((self.out / "test.sqlite").exists())
        self.assertFalse((self.out / "selection.json").exists())
        self.assertEqual(
            json.loads((self.out / "best.json").read_text()), task.baseline()
        )
        event = json.loads((self.out / "events.jsonl").read_text())
        self.assertEqual(event["decision"], "error")
        self.assertNotIn("sensitive provider text", str(event))

    def test_each_member_can_learn_from_its_own_losing_edit_without_peer_sharing(self):
        prompts = {"half": [], "quarter": []}

        def coach(name, text):
            def propose(prompt):
                data = json.loads(prompt.split("\n", 1)[1])
                prompts[name].append(data)
                return EXACT if data["previous"] and name == "quarter" else text

            return TeamMember(name, propose)

        quarter = '{"target":"x + speed * seconds / 4"}'
        team = AgentTeam([coach("half", HALF), coach("quarter", quarter)])
        result = optimize(task, team, out=self.out, rounds=2, seed=4)
        own = prompts["quarter"][1]["previous"]
        self.assertEqual(len(own), 1)
        self.assertEqual(own[0]["proposal"], json.loads(quarter))
        self.assertEqual(own[0]["decision"], "not_selected")
        self.assertEqual(prompts["half"][1]["previous"][0]["decision"], "accept")
        self.assertNotIn("seconds / 4", json.dumps(prompts["half"]))
        self.assertNotIn("challenge", json.dumps(prompts))
        self.assertEqual(result["decisions"], ["accept", "accept"])

    def test_only_one_candidate_faces_confirmation_and_no_reserved_feedback_escapes(
        self,
    ):
        from trinkle import Output, Task, Trial
        from trinkle.splits import CONFIRMATION, DEVELOPMENT

        seen, confirms = [], []

        def run(act, seed):
            val = act(x=1)["y"]
            if seed in CONFIRMATION:
                confirms.append(val)
            target = 2 if seed in DEVELOPMENT else 1
            return Trial(
                val == target,
                -abs(val - target),
                {
                    "private": seed,
                    "signal": "train" if seed in DEVELOPMENT else "reserved",
                },
            )

        def coach(name, number):
            def propose(prompt):
                seen.append(prompt)
                return json.dumps({"y": str(number)})

            return TeamMember(name, propose)

        job = Task(
            "vote",
            "Match the value",
            ("x",),
            {"y": Output("0", 0, 2)},
            run,
            feedback=("signal",),
        )
        team = AgentTeam([coach("one", 1), coach("two", 2)], challenge=True)
        result = optimize(job, team, out=self.out, rounds=2, seed=12, validation_size=3)
        self.assertEqual(result["decisions"], ["reject", "reject"])
        self.assertEqual(confirms, ([0] * 3 + [2] * 3) * 2)
        self.assertEqual(len(seen), 8)
        text = "".join(seen)
        self.assertIn('"signal":"train"', text)
        for token in (
            "reserved",
            "private",
            "seeds",
            "confirmation",
            "validation",
            "audit",
        ):
            self.assertNotIn(token, text)

    def test_no_retry_of_a_failed_transport_in_challenge_phase(self):
        calls = []

        def offline(_):
            calls.append(1)
            raise TimeoutError

        team = AgentTeam(
            [TeamMember("busy", offline), TeamMember("good", lambda _: EXACT)],
            challenge=True,
        )
        result = optimize(task, team, out=self.out, rounds=1, seed=11)
        self.assertEqual(result["accepted"], 1)
        self.assertEqual(len(calls), 1)

    def test_ties_duplicates_and_rejected_edits_are_accounted_for_by_author(self):
        # Both formulas match the target. Complete the second call first.
        ready = threading.Event()

        def slow(_):
            if not ready.wait(4):
                raise TimeoutError
            return EXACT

        def fast(_):
            ready.set()
            return '{"target":"x + seconds * speed"}'

        result = optimize(
            task,
            AgentTeam(
                [
                    TeamMember("first", slow),
                    TeamMember("second", fast),
                    TeamMember("same", lambda _: EXACT),
                ]
            ),
            out=self.out,
            seed=5,
            rounds=1,
            defer_test=True,
        )
        self.assertEqual(
            json.loads((self.out / "best.json").read_text()), json.loads(EXACT)
        )
        summary = result["team"]
        self.assertEqual(summary["first"]["accepted"], 1)
        self.assertEqual(summary["second"]["accepted"], 0)
        self.assertEqual(summary["same"]["duplicate"], 1)
        self.assertEqual(sum(m["calls"] for m in summary.values()), 3)
        self.assertEqual(sum(m["scored"] for m in summary.values()), 2)
        from trinkle import run_test

        self.assertEqual(run_test(task, out=self.out)["team"], summary)

    def test_existing_pass_takes_priority_over_higher_total(self):
        from trinkle import Output, Task, Trial
        from trinkle.splits import SplitPlan

        split = SplitPlan.draw(
            rounds=1, train_size=4, validation_size=4, test_size=4, seed=12
        )
        retained = {split.train[0], split.confirmation[0][0]}

        def run(act, seed):
            choice = act(x=0)["y"]
            if choice == 2:
                return Trial(seed not in retained, 100)
            return Trial(seed in retained, choice)

        job = Task("protect", "Keep passes", ("x",), {"y": Output("0", 0, 2)}, run)
        team = AgentTeam(
            [
                TeamMember("risky", lambda _: '{"y":"2"}'),
                TeamMember("steady", lambda _: '{"y":"1"}'),
            ]
        )
        result = optimize(job, team, out=self.out, seed=12, rounds=1, defer_test=True)
        self.assertEqual(result["team"]["steady"]["accepted"], 1)
        self.assertEqual(result["team"]["risky"]["accepted"], 0)
        self.assertEqual(result["train"]["lost"], 0)

    def test_malformed_round_can_recover_and_the_simulator_still_fails_loudly(self):
        from dataclasses import replace

        from trinkle import Trial

        answers = iter(["{}", EXACT])
        team = AgentTeam(
            [
                TeamMember("recover", lambda _: next(answers)),
                TeamMember("bad", lambda _: "not a policy"),
            ]
        )
        result = optimize(task, team, out=self.out, rounds=2, seed=12)
        self.assertEqual(result["decisions"], ["invalid", "accept"])

        def broken(act, seed):
            if act(x=1, speed=1, seconds=1)["target"] != 1:
                raise RuntimeError("simulation interrupted")
            return Trial(False)

        with self.assertRaisesRegex(RuntimeError, "simulation interrupted"):
            optimize(
                replace(task, run=broken),
                AgentTeam(
                    [
                        TeamMember("good", lambda _: EXACT),
                        TeamMember("other", lambda _: HALF),
                    ]
                ),
                out=self.out / "bad",
                rounds=1,
            )
        self.assertFalse((self.out / "bad" / "selection.json").exists())
