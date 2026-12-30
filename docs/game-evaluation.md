# Compare heuristic game policies

[Replay the published scores](../REPRODUCE.md#replay-the-three-games) to check the original cases. The command below starts a new experiment with fresh test cases. Use Python 3.12 and a new output directory. No API key is required.

```sh
export PYTHONPATH="$PWD/src"  # Skip if Trinkle is installed
python -m trinkle.games --out output/games --workers 4
```

For a quick check, add `--train-size 3 --validation-size 2 --test-size 2 --seed 19`. Small samples check the workflow only.

## Run the selected policies

Each game module exports a standard Trinkle task. The [saved rules](../validation/arcade/) reproduce the demo controllers. Omitting `--policy` runs the original starter rule.

```sh
python -m trinkle eval trinkle.games.orchard:task --policy validation/arcade/orchard.json --seeds 40100
python -m trinkle eval trinkle.games.mosaic:task --policy validation/arcade/mosaic.json --seeds 40100
python -m trinkle eval trinkle.games.slingshot:task --policy validation/arcade/slingshot.json --seeds 40100
```

## Selection and testing

1. **Training (64 cases per game).** Score the baseline and the rule candidates on identical starts. Keep the three candidates with the most passes. Higher mean game score breaks ties, followed by declaration order.
2. **Validation (32 cases).** Compare those three with the baseline on the same fresh cases. Select by passes, then mean score. Exact ties favor the baseline, then training order. Freeze all three games' choices before drawing any tests.
3. **Test (100 cases).** Draw new cases independently of `--seed`. Save all three draws before scoring. Run the frozen selection and baseline on each case. Report passes, mean score and paired gains and losses. Test outcomes never change the selection.

This is selection from a fixed library. The agent optimization loop has its own [confirmation rules](feedback.md#selection-and-evidence). Compare points within each game because scoring scales differ.

Each game excludes demo seed 40100 and development seeds 100000–106999. Orchard also excludes equivalent starting boards, and Mosaic excludes equivalent sequences of the first two bags (12 pieces). Mosaic always starts empty. The same groups cannot recur across splits. Slingshot separates seed IDs. These checks cover the sampled game settings.

## Compare a revision against its predecessor

Add or edit a rule in the game's `CANDIDATES` dictionary. The name `baseline` is reserved for the reference rule. To compare it with a previous winner, use a new output directory and pass the previous experiment to the runner.

```sh
python -m trinkle.games --previous output/games --out output/upgrade --workers 4 \
  --seed 41 --train-size 128 --validation-size 128 --test-size 300
```

The previous winner becomes the baseline. Its rule and the IDs to exclude come from checksum-verified files. The runner never reads previous test outcomes. Each new plan excludes all earlier training, validation and test cases in that chain, including equivalent openings when the game defines them. A winner named `baseline` retains the previous rule. Keep game rules and scoring fixed when comparing revisions.

## Inspect and replay

`summary.json` reports each stage. The game directories contain the candidate rules, stage reports, frozen file hashes and exact test seeds. `checksums.json` covers the result files. Repeat `--seed` (default 20261230) to reproduce training and validation. From the same code revision, verify the saved experiment offline.

```sh
python -m validation.game_replay output/games
```

The checker verifies file and simulator hashes, reconstructs the splits and checks for repeated openings. It recounts the training and validation logs to confirm the shortlist and winner. It then reruns both frozen policies on every archived test seed and compares every recorded metric. It leaves the experiment untouched and draws no new cases.

Checksums detect file changes. Keep a trusted copy of the release digest to verify provenance.

## Results and demos

In the first experiment, the selected policies were `space`, `seal` and `bank_intercept`. We kept the game rules, budgets and scoring fixed for each episode. We then added candidates, doubled the training sample and increased validation from 32 to 128 cases per game. Each row below compares the previous and selected rules on the **same 300 new test cases**. Gained and lost count cases that switched outcome.

| Game | Selected rule | Train | Validation | Before | After | Gained | Lost |
|---|---|---:|---:|---:|---:|---:|---:|
| Orchard | `smooth_space` | 125/128 | 128/128 | 289 | 296 | 10 | 3 |
| Mosaic | `well_seal` | 127/128 | 128/128 | 292 | 299 | 8 | 1 |
| Slingshot | `bank_intercept` retained | 128/128 | 128/128 | 300 | 300 | 0 | 0 |

* Orchard slightly favors neighboring tiles of similar value when ranking moves. The policy scores the visible board before the new tile appears. Matching seeds give identical openings. Later tile locations depend on the moves.
* Mosaic penalizes deep single-column gaps that can trap future pieces. It scores legal placements of the current piece without looking ahead in the bag.
* Slingshot reflects the target across a wall and predicts where the ball will return. The same rule won both rounds. Perfect play on this draw does not establish robustness to different gravity or target speeds.

Download and unzip the [experiment archive](https://github.com/CoreSheep/trinkle/releases/download/arcade-v1/trinkle-games.zip) into `output/`. At the `arcade-v1` tag, check the upgrade and render all three videos using Pillow 13, FFmpeg with libx264 and Avenir Next or DejaVu Sans. Each video replays the selected rule from demo seed 40100. Tile motion interpolates between recorded moves. Slingshot samples its 60 Hz trajectory at 30 fps.

```sh
python -m validation.game_replay output/upgrade
python -m studio.game_replays --run output/upgrade --out output/videos
```

The archive also contains the first experiment under `games/`. Its simulator hashes predate the two new observations. Verify that run with `python -m validation.game_replay output/games` at [the original revision](https://github.com/CoreSheep/trinkle/tree/e30ab3614baf04b1b02633c2d18471f0514bdd64).
