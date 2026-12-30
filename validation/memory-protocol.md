# Offline memory comparison protocol

Registered before the first comparison. This measures deterministic local coaches,
with no provider, retries or network. Run from the repository root into a fresh path.

```sh
PYTHONPATH=src python3.12 -S -m validation.memory_ablation --jobs 6 --out output/memory-ablation
```

## Tasks and blocks

Use twelve matched blocks per task. Starting at seed 1001, take the first twelve
increasing split seeds for which validation groups never intersect other blocks'
training, confirmation or validation groups in either direction. Keep the standard
split planner's within-run exclusion of equivalent cases. Training and confirmation
groups may recur in independently reset blocks. No run inherits another's memory,
strategy, policy or scores. All four arms in a block use the same initial task
default, authors, ordered cases, twelve rounds and single-worker evaluator.
Parallelism across blocks affects only timing. Rotate arm order by block.

| Task | Train | Each confirmation and validation | Test | Calls | Simulator trials | Train pass target |
|---|---:|---:|---:|---:|---:|---:|
| Catch | 16 | 64 | 64 | 52 | 2512 | 100% |
| Drift | 48 | 64 | 64 | 28 | 3056 | 75% |
| Orchard | 16 | 12 | 64 | 28 | 776 | 75% |

* Catch uses the unchanged early and late coaches with peer challenges. The
  coaches ignore advice. This checks for unintended changes in ordinary behavior.
  Group by seed.
* Drift uses a Catch variant with constant acceleration, velocity-dependent drag
  and wind. Group identical worlds by integer seed divided by four, rounded down.
  Fit a linear combination of motion terms to minimize absolute intercept error.
* Orchard uses the shipped game, default gain rule and exact opening-board groups.
  Tune bonuses for space, pairs, ready fruit and corner value and penalize roughness.

Drift and Orchard use the same two deterministic local search methods without
challenges. One varies individual weights and one varies several together.
Sample candidate directions from the visible training context, excluding the
incumbent and recent drafts. Apply the same rule in every arm. When present,
avoid the recalled draft too. Repair can interpolate a promising old draft with
the incumbent. Exploration favors a different direction. Coaches never query
the simulator, a run index, an arm name or held-out feedback.

## Spending and stopping

Compare off, fixed recall, adaptive recall with four probe calls, and fixed
recall with four additional ordinary proposals. In the last arm, append a second
answer to the proposal wave on rounds 4, 6, 8 and 10, alternating authors.
Use the next candidate from that author's same fixed context. Deterministic
Catch simply repeats its answer. Score, deduplicate and rank these like ordinary
drafts, with the same single confirmation slot. Mark this control in the plan.

Each arm has the same task-specific ceilings in the table. Include failures
and probes. Count actual calls, prompt and answer UTF-8 bytes, and every trial
through validation. No model tokens are used or billed in any arm. Cap combined
text at 16 KiB per call. Make no token-efficiency inference. Trial ceiling equals
(1 + call ceiling) × train size + 26 × validation size, including baseline,
at most twelve paired confirmations and paired validation. Test is separate.
Do not recycle unused calls or stop on success. Abort on infrastructure failure,
mismatched plans or a budget violation. Do not select or drop blocks by score.

## Endpoints and selection

Report validation passes, gains and losses against the initial policy. Compare
arms case by case, including wins, losses and the mean difference in validation
pass rates. Resample whole matched blocks with replacement 10,000 times using
seed 2026 for descriptive 95% percentile intervals. Keep tasks separate.
Twelve blocks give limited precision. Intervals are exploratory, with no
adjustment for multiple comparisons.

Count all within-round duplicate rejections and the fraction of scored ordinary
policies repeating earlier serialized content within the run. Record invalid
answers, errors, probes, opportunities, skips and promotions including zeros.
Report elapsed wall time and calls and trials used. Record costs at first reaching
the training target with the initial or a confirmed incumbent, through the last
trial of that round. Report misses separately and summarize successful runs'
costs only. Timing includes local overhead and is descriptive.

A useful gain requires at least five percentage points, a paired interval
strictly above zero and no increase in total validation passes lost relative to
the initial policy. For each task, choose adaptive only if it meets all three
criteria against off, fixed and the extra-proposal control. Otherwise choose
fixed if it clears them against off, else off. Catch always selects off.
Within the chosen mode select the most validation passes, then fewest losses
against initial, highest validation mean and earliest split seed. The extra arm
is a spending control only.

Run every comparison with deferred testing. Save one frozen choice per task.
Before any comparison, pin the union of all twelve blocks' train, confirmation
and validation seeds per task as test exclusions on every arm. Separately test
only the chosen run once with all these groups excluded from the reserved draw.
Check its groups against all comparison groups. Treat overlap as an error
without redrawing.
