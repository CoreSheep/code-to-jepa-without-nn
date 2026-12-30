# Compare heuristic game policies

Run Mosaic, Orchard and Slingshot locally with Python 3.12. The games use the standard library and need no API key. Use a new directory for each experiment.

```sh
python -m trinkle.games --out output/games --workers 4
```

For a quick check, add `--train-size 3 --validation-size 2 --test-size 2 --seed 19`. Small samples check the workflow only.

## Selection and testing

1. **Training (64 cases per game).** Score the baseline and five fixed rule candidates on identical starts. Keep the three candidates with the most passes. Higher mean game score breaks ties, followed by declaration order.
2. **Validation (32 cases).** Compare those three with the baseline on the same fresh cases. Select by passes, then mean score. Exact ties favor the baseline, then training order. Freeze all three games' choices before drawing any tests.
3. **Test (100 cases).** Draw new cases independently of `--seed`. Save all three draws before scoring. Run the frozen selection and baseline on each case. Report passes, mean score and paired gains and losses. Test outcomes never change the selection.

This is selection from a fixed library. The agent optimization loop has its own [confirmation rules](feedback.md#selection-and-evidence). Compare points within each game because scoring scales differ.

Each game excludes development seeds 100000–104999. Orchard also excludes equivalent starting boards, and Mosaic excludes equivalent sequences of the first two bags (12 pieces). Mosaic always starts empty. The same groups cannot recur across splits. Slingshot separates seed IDs. These checks cover the sampled game settings.

## Inspect and replay

`summary.json` reports each stage. The game directories contain the candidate rules, stage reports, frozen file hashes and exact test seeds. `checksums.json` covers the result files. Repeat `--seed` (default 20261230) to reproduce training and validation. From the same code revision, verify the saved experiment offline.

```sh
python -m validation.game_replay output/games
```

The checker verifies file and simulator hashes, reconstructs the splits and checks for repeated openings. It recounts the training and validation logs to confirm the shortlist and winner. It then reruns both frozen policies on every archived test seed and compares every recorded metric. It leaves the experiment untouched and draws no new cases.

Checksums detect file changes. Keep a trusted copy of the release digest to verify provenance.
