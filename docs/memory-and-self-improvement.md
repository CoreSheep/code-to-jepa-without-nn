# Memory and recursive self-improvement

**Experimental, off by default.** [Run the offline example](agent-teams.md#team-memory) · [Compare the four search modes](../validation/memory-results.md)

Can a team learn **how to propose better edits** while it learns to solve a task? Start with one choice an agent makes repeatedly. When a past edit fixed some cases but broke others, should it repair that edit or try a different approach?

Each team member keeps a private record of its training experiments. The team tests one change to its search strategy at a time. Trinkle keeps control of scoring, budgets and promotion. The policy stays fixed during each simulation.

| Decision | Behavior |
|---|---|
| What persists? | Eight distinct drafts per member for one run. Only reviewed strategy presets can cross runs. |
| What can improve itself? | The rule that selects a past edit and the advice for using it. Each successful revision becomes the parent of the next. |
| What can it cost? | Fixed recall adds no calls. Adaptive recall requires an explicit budget and adds at most one probe per team round. |

## Architecture

```mermaid
flowchart TD
    M["Private training memory"] -->|one example per author| P["Parallel proposals"]
    S["Current search strategy"] --> P
    P --> C["Optional peer challenges"]
    C --> R["Rank ordinary drafts on the same training cases"]
    R -->|scored drafts only| M
    R -->|one eligible finalist| G["Fresh confirmation"]
    G -->|keep or replace policy| I["Incumbent"]
    I -->|next round| P
    P -->|one ordinary proposal| B["Paired training comparison"]
    S -->|change one field| X["Isolated probe by the same author"]
    X --> B
    B -->|two wins update the next round| S
    I -->|end of search| F["Freeze policy and plan"]
    F --> V["Validation"]
    V --> T["One test of the chosen run"]
```

**The inner loop changes policy code.** Keep [Search](../src/trinkle/search.py) and the [selection loop](../src/trinkle/loop.py) in charge. Members see one incumbent, propose in parallel and optionally challenge one scored peer. Only the highest-ranked eligible draft can face fresh confirmation. Both gates require preserving every existing pass and improving passes or, on a tie, mean score.

**The outer loop changes how an author searches.** A probe is a second answer from the same author under a different strategy. It can change future prompts only. It cannot enter the contest, become a peer, displace the finalist or consume a confirmation batch.

The recursion stops at the search strategy. An improved strategy shapes the next draft and becomes the starting point for its own next revision. The update rule, evaluation code, provider permissions and spending limits stay fixed.

### A concrete reason to remember

In the offline [Catch example](../examples/catch.py), the two coaches make opposite timing errors. On commit `0779d24`, three rounds produced **12 calls, 10 scored drafts and 4 distinct policies** by serialized content. The first challenge solved all 12 training cases. Later rounds repeated earlier drafts. These coaches ignore advice, making them a useful negative control. The experiment measures repetition. Speedup remains an open question.

```sh
PYTHONPATH=src python3.12 -S -m trinkle optimize examples.catch:task \
  --team examples/catch-team.json --rounds 3 --seed 15 --train-size 12 \
  --validation-size 8 --test-size 32 --defer-test --out output/catch-baseline
```

Use a new output path. Count the attempts with status `scored` in `events.jsonl` and compare their serialized policies. The command stops after validation.

## 1. Memory for each author

[Search.history](../src/trinkle/search.py) keeps two recent entries per author. Memory adds one older example when available.

1. **Read once.** Snapshot memory and strategies before the proposal wave. Use the same snapshot for challenges and probes. A challenge still receives only the explicitly assigned peer and its permitted training feedback.
2. **Write once.** After both ordinary waves and before confirmation, capture each valid, distinct, scored draft directly from the training comparison, including losing edits. Commit in phase and declaration order. Ignore invalid replies, duplicates, provider errors and probes. Never parse the mixed-stage event log into memory.
3. **Remember the evidence.** Keep the last eight distinct drafts per author, refreshing repeated digests. Store the round, phase, originating incumbent digest, checked JSON rule, training pass mask and mean. A mask records which training cases passed. Require the exact task and ordered training batch. Masks stay in the coordinator. Discard the archive at freeze or abort.
4. **Compare again.** Recompute gains and losses against the current incumbent's mask. An old improvement may now be a regression. Skip the incumbent and rules already present in the author's ordinary history. Never use an old score to bypass simulation.

For example, an edit that adds three catches and loses one fails the normal gate. Its author can still see the clause that helped and try to preserve the missing catch. A different author cannot read that private history.

**Prompt boundary.** Send at most one example, capped at 2 KiB of UTF-8 JSON. Include only changed outputs, canonical expressions rendered from validated syntax, paired gains, losses and mean delta. Skip an oversized example intact. Treat expressions as data. Exclude identifiers for cases or runs, private masks, raw metrics, tool output, free-form notes and error text. Keep the existing training metric allowlist.

Ordinary history already reveals whether an edit was accepted, and members see the new incumbent. That signal remains. Neither memory nor strategy credit reads the confirmation decision, scores or cases. Validation and test results have no path back to either loop. Trusted local callables and CLIs still need their own process and filesystem controls.

## 2. A strategy that can revise itself

Each member starts with the same two choices. The host owns the allowed values and instruction text.

| Field | Initial value | Alternative |
|---|---|---|
| `retrieve` | `gains` picks the most newly solved cases, then the fewest losses | `losses` picks the most lost passes, then the most gains |
| `advice` | `repair` asks how to retain gains while recovering losses | `explore` asks for a different rule that avoids the observed failure |

Break retrieval ties by recency, then policy digest. Fixed mode keeps its starting strategy, including any imported preset. With no eligible example, use the normal prompt.

### One paired experiment

1. Rotate through authors with a scored first-wave draft and an eligible example. For one author, flip one field of its current strategy. Try advice first, then retrieval. Keep a single pending experiment for the team. Require room for two probes and a later round to use the result.
2. After ordinary scoring, make a stateless call with the same member, model settings, incumbent, history, focus and training feedback. Only the selected example or advice differs. Skip identical prompts. Reuse the ordinary first-wave report and score the probe on the exact same training batch. Keep probe state and deduplication separate.
3. Count a win only when the probe satisfies [`beats`](../src/trinkle/eval.py) against **both** the ordinary draft and the incumbent. Repeat with the same author and strategy pair in the next round. Require a different training context, identified by the incumbent and rendered training examples, excluding decisions and round numbers.
4. Two wins promote the child for the next round. Record the parent digest and increment the strategy version. A tie, loss, invalid response, outage or incomplete pair keeps the parent. Expire a pending win if the next round lacks a distinct eligible context. Rotate authors after resolution and alternate fields on each author's next attempt. Never nest probes or probe the final round.

**Example, illustrative only.** An author starts with `gains + repair`. Two paired wins move it to `gains + explore`. Its next experiment tries `losses + explore`. If that drops a previously solved case, the author keeps `gains + explore`. The two wins are a conservative local rule. They do not establish generalization.

**Why pay for a probe?** A running win rate mixes easy and hard opportunities as the policy changes. Pairing holds the author, cases and starting policy constant. A fresh model sample can still win by chance, so the evaluation below also measures what the same budget buys in ordinary proposals.

## 3. Integration and cost

Use the optional memory setting in [AgentTeam](../src/trinkle/team.py) and the [team JSON reader](../src/trinkle/__main__.py). The following fragment shows an adaptive team setting.

```json
{
  "memory": { "mode": "adaptive", "probe_calls": 4 }
}
```

| Mode | Behavior |
|---|---|
| `off` or omitted | Keep current prompts, ordering, artifacts and call counts. |
| `fixed` | Enable private recall without strategy experiments. |
| `adaptive` | Enable recall and bounded paired probes. Require stateless calls and an explicit cap of at least two calls. |

Start with teams and deterministic JSON rule tasks. Use `AgentTeam(..., memory=MemoryConfig(mode="adaptive", probe_calls=4))` in Python. Require an isolated session for each probe and reject unsupported configurations before calling providers. Single-agent runs and sandboxed Python keep their existing behavior. No new dependencies.

**Cold start matters.** With one scored proposal per author per round and no challenges, the first edit falls out of ordinary history in round 4. Two wins could first change round 6. The default three rounds cannot benefit from adaptation. Skip unaffordable pairs and report why. Start experiments with 12 rounds and record opportunities, skips and promotions, including zero.

| Owner | Responsibility |
|---|---|
| [memory.py](../src/trinkle/memory.py) | Store bounded training evidence and retrieve one example per author. |
| [strategy.py](../src/trinkle/strategy.py) | Decide promotions and replay them from paired counts. |
| [presets.py](../src/trinkle/presets.py) and [splits.py](../src/trinkle/splits.py) | Validate source identity and exclude all ancestor groups. |
| `search.py` | Own per-run state. Build prompts, isolate probes, order writes and log attribution. |
| `loop.py` and `records.py` | Pin settings and strategy schema in the plan. Preserve ordinary selection, freeze, deferred test and recovery. |
| [Task](../src/trinkle/eval.py) and [Evaluator](../src/trinkle/batch.py) | Keep the current reset, scoring and worker boundaries. No memory reaches the policy or workers. |

For **N** members, **R** rounds and probe cap **B**, ordinary calls are at most **N × R** or **2 × N × R** with challenges. Probes add at most **min(B, R − 1)** calls and as many training batches. Charge failures to the cap. Count transport retries separately and disable them for controlled comparisons. Do not start a probe without room for the full comparison. Exhaustion leaves ordinary selection running. Simulator errors still abort.

For example, two members over 12 rounds with challenges and a four-call cap can make up to 48 ordinary calls and 4 probes. With 12 training cases, the probes add at most 48 simulator trials.

When enabled, write `strategy.json` under the run directory with ordered strategy versions, example digests, both paired comparisons, mean deltas, reasons and costs. Link ordinary attempts by round, phase and member. Hash this record in `selection.json` before validation and verify it on deferred test and resume. Leave `plan.json` immutable. Replaying decisions requires no provider calls. Generating identical model text is outside this guarantee.

## 4. How to decide whether it helps

The [offline Catch example](../examples/recall.py) exercises promotions by construction. The [registered experiment](../validation/memory-protocol.md) keeps the original Catch coaches as a negative control and uses memory-aware search on Drift and Orchard. Read the [results and limitations](../validation/memory-results.md) before enabling memory.

| Check | Required evidence |
|---|---|
| Compatibility | With memory off, existing team prompts, ties, scored drafts and decisions match. |
| Isolation | Seed private and reserved fields with unique markers. Inspect prompts, memory and probe records. Reverse completion order, switch worker counts and verify identical decisions. |
| Learning | Demonstrate two generations, a losing child, stale evidence after a policy change, eviction, failed probes and cap exhaustion. A strong probe can never win the current round. |
| Recovery | Replay strategy decisions offline. Verify one confirmation finalist, freeze before validation, one reserved test and resume without agents or memory. |

**Run an ablation.** Compare off, fixed and adaptive on matched plans. Include a control that spends the probe allowance on additional ordinary proposals with fixed recall. Hold the team, initial policy, ordered cases and round count constant. Predeclare tasks, repeat count, minimum useful gain and equal ceilings for calls, tokens and simulator trials. Charge probes and failures. If a provider cannot report usage, report that gap and avoid token-efficiency claims.

Compare paired validation pass rates within each task. Report gains and losses, uncertainty across independent runs, time and cost to target, missed targets and duplicate rates. Keep validation outside adaptation. Test only the chosen frozen run once per task.

Keep adaptive mode experimental unless it beats fixed recall and the extra-proposal control on paired validation at the agreed cost without increasing losses. If fixed recall performs just as well, ship the simpler option.

## 5. Cross-run strategy presets

The current [split planner](../src/trinkle/splits.py) excludes repeated scenario groups within one run. Cross-run memory can quietly turn a held-out board into a familiar one.

Export only a strategy preset at freeze, before validation. Export requires deferred testing and permanently closes the source run to testing. Import a reviewed preset by explicit digest. Require a matching task revision covering simulator, scorer and grouping logic, the task contract, policy mode, model configuration and strategy schema. Keep a private manifest of source scenario groups across the full ancestry. Exclude them from downstream evaluation, including the deferred test draw, and preserve those exclusions on resume. Fail closed if provenance is missing or there are too few fresh groups. Seed identity alone cannot rule out equivalent scenes.

Compare a cold start with a preset on identical fresh plans. For Mosaic, exclude every previously seen [opening](../src/trinkle/games/mosaic.py), even under a new seed. For a robot, hold out whole object or disturbance families. If the preset only helps familiar starts, keep it local.

Reusable examples and transfer to new task families remain future work. Keep automatic source rewrites, shared provider transcripts and changes to scoring, split rules or sandbox permissions out of scope.
