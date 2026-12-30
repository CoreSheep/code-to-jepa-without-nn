# Does team memory improve policy search?

**Keep memory off by default.** Fixed recall reduced repeated drafts on two tasks. Pass rates moved in opposite directions and neither change cleared the [predeclared threshold](memory-protocol.md#endpoints-and-selection). Adaptive recall used 72 extra calls across the primary study and changed no strategies.

These numbers describe deterministic local coaches with two authors, 12 rounds and 12 paired blocks per task. They say little about paid models or other simulators. The [separate Catch example](../examples/recall.py) deliberately makes exploration useful to exercise the promotion path. It is excluded from all comparisons.

## Validation accuracy and cost

Each row sums 12 runs. Calls include probes, failures and duplicates. Trials include the initial policy, proposals, probes, confirmations and validation. Seconds sum elapsed time per run on a shared machine with six concurrent blocks. Treat them as descriptive. No agent used a network, tokens or retries.

| Task | Mode | Passed | Rate | Gained / lost vs. initial | Calls | Trials | Seconds | Repeated drafts |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Catch | Off | 768/768 | 100% | 754 / 0 | 576 | 10,368 | 0.42 | 89.2% |
| | Fixed | 768/768 | 100% | 754 / 0 | 576 | 10,368 | 0.55 | 89.2% |
| | Adaptive | 768/768 | 100% | 754 / 0 | 576 | 10,368 | 0.50 | 89.2% |
| | Extra proposals | 768/768 | 100% | 754 / 0 | 624 | 10,368 | 0.50 | 89.2% |
| Drift | Off | 143/768 | 18.62% | 143 / 0 | 288 | 19,520 | 0.57 | 17.7% |
| | Fixed | 152/768 | 19.79% | 152 / 0 | 288 | 19,904 | 0.69 | 15.3% |
| | Adaptive | 152/768 | 19.79% | 152 / 0 | 324 | 21,632 | 0.72 | 15.3% |
| | Extra proposals | 156/768 | 20.31% | 156 / 0 | 336 | 23,104 | 0.74 | 14.6% |
| Orchard | Off | 139/144 | 96.53% | 94 / 2 | 288 | 6,144 | 20.21 | 7.6% |
| | Fixed | 138/144 | 95.83% | 94 / 3 | 288 | 6,168 | 20.22 | 6.9% |
| | Adaptive | 138/144 | 95.83% | 94 / 3 | 324 | 6,744 | 22.13 | 6.9% |
| | Extra proposals | 136/144 | 94.44% | 92 / 3 | 336 | 6,936 | 22.89 | 10.7% |

The extra arm spent its full allowance on ordinary proposals with fixed recall. Only ordinary drafts can win confirmation. Repetition counts scored ordinary drafts seen earlier in the same run. Within-round duplicates are rejected separately. The unchanged Catch coaches repeated 132 no-op edits per arm and the extra arm produced 48 duplicates. No provider failed.

### Paired comparisons

Each entry gives the difference in percentage points, its descriptive 95% interval and the number of cases won / lost against the other mode. We resampled entire matched blocks 10,000 times. Twelve blocks give limited precision. Intervals have no adjustment for multiple comparisons.

| Comparison | Drift | Orchard |
|---|---|---|
| Fixed vs. off | +1.17 [−2.21, +5.21] · 18 / 9 | −0.69 [−4.86, +3.47] · 2 / 3 |
| Adaptive vs. off | +1.17 [−2.21, +5.21] · 18 / 9 | −0.69 [−4.86, +3.47] · 2 / 3 |
| Adaptive vs. fixed | 0 [0, 0] · 0 / 0 | 0 [0, 0] · 0 / 0 |
| Adaptive vs. extra | −0.52 [−5.21, +4.56] · 23 / 27 | +1.39 [−1.39, +4.86] · 5 / 3 |

All Catch comparisons tied. Its recent history left no older eligible example. Drift and Orchard each offered 108 eligible rounds. In each task the team ran 36 probes and skipped 108 of 144 rounds, including rounds without eligible examples. Starting a pair requires two calls in reserve. The one first win on Orchard expired when the next context repeated. No child won twice. Adaptive and fixed matched case for case, with adaptive using 12.5% more calls on each of these two tasks.

### Cost to the training target

| Task | Target | Runs reaching it per arm | Mean calls / trials on success | Mean seconds in off / fixed / adaptive / extra |
|---|---:|---:|---:|---|
| Catch | 100% | 12/12 | 4 / 208 | 0.008 / 0.013 / 0.009 / 0.009 |
| Drift | 75% | 0/12 | No hits | No hits |
| Orchard | 75% | 12/12 | 2.67 / 84.67 | 0.284 / 0.283 / 0.283 / 0.284 |

Catch and Orchard usually reached the target before recall was available. All Drift runs missed it. These results provide no evidence that recall shortened optimization.

## Transfer across runs

The [secondary experiment](transfer-protocol.md) retained every source, including unchanged presets. The 12 Drift sources cost 324 calls, 21,712 trials and 0.85 s, including 36 probes. None promoted a change. Both destinations scored 212/768 (27.60%), gaining 212 and losing zero against their initial policies. Each used 288 calls and 21,952 trials. Cold took 0.78 s and warm took 0.79 s. The paired difference was 0 [0, 0], with zero wins or losses. With identical strategies, this checks the transfer plumbing only. The value of reusing a learned change remains unknown.

## One reserved test per task

We froze the three choices before drawing fresh cases. All modes used the same selection cases within each block. Test groups were disjoint from all 12 blocks for their task. The [selection rule](memory-protocol.md#endpoints-and-selection) chose **off** three times. These tests measure those selected runs only. The comparative evidence above comes from validation. The Orchard search starts with the default rule and uses a separate protocol from the published arcade benchmark.

| Task | Selected split seed | Selected validation | Initial test | Selected test | Gained / lost | Overlap |
|---|---:|---:|---:|---:|---:|---:|
| Catch | 1009 | 64/64 | 3/64 | 64/64 | 61 / 0 | 0 |
| Drift | 1003 | 31/64 | 0/64 | 27/64 | 27 / 0 | 0 |
| Orchard | 1001 | 12/12 | 22/64 | 64/64 | 42 / 0 | 0 |

Drift's selected run passed fewer fresh cases than validation cases. The controls reduce leakage risk. They cannot rule out overfitting or shifts beyond the chosen scenario groups.

## Reproduce

A second run with four concurrent blocks reproduced all 180 frozen selection manifests and every reported measurement except timing. It stopped before reserved testing.

The [evidence](memory-results.jsonl) contains one row per run, with ordered validation pass bits, and three final rows with frozen rules and reserved test starts. Recount the selections and replay the recorded starts with Python 3.12 from the repository root.

```sh
PYTHONPATH=src python3.12 -S -m unittest tests.test_memory_evidence
```

For a new experiment use fresh directories. The first two commands stop after validation. The last command opens only the three selected runs. It draws new reserved tests, so their scores can differ. Keep these cases out of future tuning.

```sh
export PYTHONPATH=src
python3.12 -S -m validation.memory_ablation --jobs 6 --out output/memory-comparison
python3.12 -S -m validation.memory_transfer --out output/memory-transfer
python3.12 -S -m validation.memory_results --primary output/memory-comparison \
  --transfer output/memory-transfer --out output/memory-results.jsonl
```
