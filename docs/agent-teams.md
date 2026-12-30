# Multi-agent policy optimization

A team searches for one policy to run in the simulator. Each member can use a different model, coding agent or local function. Members work from the same incumbent. The simulator scores their code.

## Run a team offline

From a Python 3.12 checkout, run the [two local coaches](../examples/catch.py) with [this team](../examples/catch-team.json).

```sh
export PYTHONPATH="$PWD/src"  # Skip if Trinkle is installed
python -m trinkle optimize examples.catch:task --team examples/catch-team.json \
  --rounds 1 --seed 15 --train-size 12 --validation-size 8 --test-size 32 \
  --workers 2 --defer-test --out output/catch-team
python -m trinkle test examples.catch:task --run output/catch-team
```

The coaches deliberately underestimate and overestimate travel time. In the challenge phase each tries the midpoint of its own prediction and its peer's. This example demonstrates how a counterproposal can win. The two biases cancel by construction.

## Mix models

Save the following as `team.json`. Set the [credentials](feedback.md#agent-sdks) outside the file, install the two SDK extras and choose model IDs available to your accounts.

```json
{
  "parallelism": 2,
  "challenge": false,
  "members": [
    {
      "name": "timing",
      "agent": "openai-sdk",
      "model": "gpt-5.4-mini",
      "focus": "Check the timing of the release."
    },
    {
      "name": "recovery",
      "agent": "claude-sdk",
      "model": "claude-sonnet-4-6",
      "focus": "Look for a stable recovery after a miss."
    }
  ]
}
```

With the [simulation setup](../REPRODUCE.md#run-locally), this command makes paid calls and stops after validation.

```sh
python -m trinkle optimize penspin --team team.json --rounds 2 --defer-test --out output/spin-team
```

Use a trusted team file. Each member needs a unique `name` and an `agent` from the [provider and CLI list](feedback.md#models-and-agents), an SDK, or an importable `module:callable`. A local callable runs with your permissions. It receives a prompt and returns a JSON edit or, in [Python mode](feedback.md#complete-python-policies), a complete module.

Set `model`, SDK `retries` and compatible API `base_url` per member. Member `timeout` and `max_tokens` override command defaults where supported. Custom callables must enforce their own time limits. Treat names, focus text and model IDs as public run metadata.

## Python API

```python
from pathlib import Path
from examples.catch import early, late, task
from trinkle import AgentTeam, TeamMember, optimize

team = AgentTeam(
    [TeamMember("early", early), TeamMember("late", late)],
    parallelism=2,
    challenge=True,
)
result = optimize(task, team, rounds=1, seed=15, out=Path("output/python-team"))
print(result["team"], result["test"])
```

## Team memory

Memory is optional for JSON rule teams. Single authors and full Python policies keep their existing workflow. In Python, import `MemoryConfig` from `trinkle` and pass `memory=MemoryConfig("adaptive", probe_calls=4)` to `AgentTeam`. In a team file, add a top-level `"memory"` object as in [this example](../examples/recall-team.json).

| Mode | What the agent sees | Extra calls |
|---|---|---|
| `off` (default) | Its two recent edits | None |
| `fixed` | Up to one older example from its eight most recent distinct training drafts | None |
| `adaptive` | The same recall, with experiments on which draft to retrieve and how to use it | At most one probe per team round, limited by `probe_calls` (at least 2) |

A probe tries a different search strategy. It can only affect the next round after two consecutive paired wins. It cannot replace a finalist. Allow enough rounds for older drafts to accumulate. The [offline example](../examples/recall.py) deliberately gives exploration a larger step so you can inspect a promotion. See the [separate comparison](../validation/memory-results.md) for measured outcomes.

```sh
export PYTHONPATH=src
python3.12 -S -m trinkle optimize examples.recall:task --team examples/recall-team.json \
  --rounds 12 --train-size 16 --validation-size 16 --seed 15 --defer-test \
  --export-preset --out output/recall-source
```

Check `strategy.json` for evidence, probe costs and version history. Review `preset.json` and its SHA-256 in `selection.json`. Keep the source directory together. Only the strategy choices transfer. A source exported at freeze can never be tested. For an ordinary run, omit `--export-preset`.

```sh
digest=$(python3.12 -c 'import json; print(json.load(open("output/recall-source/selection.json"))["preset.json"])')
python3.12 -S -m trinkle optimize examples.recall:task --team examples/recall-team.json \
  --rounds 12 --train-size 16 --validation-size 16 --seed 16 --defer-test \
  --preset output/recall-source/preset.json --preset-sha256 "$digest" --out output/recall-warm
```

Add `--cold-start` and change the output directory to compare on the same fresh scenarios with the default strategy. Test only your chosen run. Pin a trusted digest separately when sharing experiments. A hash alone cannot establish that the source is trustworthy.

- Adaptive mode uses independent API or SDK requests. For local callables and CLIs, set `stateless: true` only if you guarantee a clean session on every call. Local code runs with your permissions.
- Transfers require a stable task `revision`, a `case_group` returning finite JSON scalars or tuples, and matching team settings. Pin a member `revision` for each custom callable or CLI, including its model and implementation. Increment revisions when behavior changes.
- Every downstream split excludes all ancestral scenario groups. A task with too few fresh groups fails before a conflicting draw is used. See the [design and limits](memory-and-self-improvement.md).

## How a round works

1. **Propose.** Each member gets the same incumbent and filtered training feedback, its own focus and up to two previous edits. Trinkle scores distinct proposals on identical training cases.
2. **Challenge, optionally.** Set `challenge` to `true` to share a scored peer policy and its filtered training feedback across members, potentially across providers. Each available member challenges the next different author in declaration order. It submits a concrete alternative relative to the incumbent. No eligible peer means no extra call.
3. **Select.** A proposal must retain all incumbent passes and improve the pass count or, at equal count, the mean score. Rank eligible drafts by passes, then mean. Ties favor the first proposal wave, then configuration order. Only the best eligible draft gets a fresh confirmation batch. A failed confirmation ends the round with the incumbent unchanged.
4. **Freeze.** The [existing validation and test protocol](feedback.md#selection-and-evidence) applies. Neither agents nor peer challenges receive confirmation scores, validation results, test data or seed IDs. All members see the current policy in the next round.

## Cost and failure handling

Teams support 2–32 members. Each round makes one call per member and up to one more per challenger, plus any configured SDK retries. `parallelism` limits concurrent calls (default 4, range 1–32). `--workers` separately distributes simulator cases across processes. Candidate policies are evaluated in order. Complete Python policies require one simulation worker and stay in Docker.

A failed provider skips its challenge. Invalid edits and duplicate proposals do not displace valid candidates. If every call fails, the run stops before validation or testing. Simulator errors propagate. Inspect `events.jsonl` for each attempt, peer, score and finalist. The `team` field in `summary.json` counts calls, scored edits, duplicates, invalid edits, errors and accepted revisions by author. Calls exclude internal retries. Memory runs record probe counts separately in `memory` and Trinkle SDK retry counts in `sdk_retries` when applicable. External harnesses own their internal retry costs.

Parallel calls can reduce waiting time. More candidates also cost more simulation trials. Compare elapsed time, call counts and validation scores at equal budgets before choosing a team. Reserve the independent test for that choice.
