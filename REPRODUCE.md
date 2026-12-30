# Reproduce the results

From the repository root, `python3 verify.py` checks the seven-task logs, seed list and source hashes offline. It also recomputes the reported median times and MuJoCo returns from saved records. To rerun the simulations, choose a row below. No API keys are needed.

| Experiment | Published passes | Requirements |
|---|---:|---|
| [Three games](#replay-the-three-games) | 895/900 | Python 3.12 and the public game archive |
| [Seven tasks](#run-locally) | 996/1,000 | Apple Silicon and the pinned simulator |
| [Second independent draw](#second-independent-draw) | 993/1,000 | Matching `validation-v2` checkout and simulator |

## Replay the three games

```sh
PYTHONPATH=src python3.12 -m validation.game_replay --published
```

This downloads the [arcade-v1 archive](https://github.com/CoreSheep/trinkle/releases/tag/arcade-v1), checks its SHA-256 digest before extraction, and replays both policies on every saved test start. Expect 296 selected passes for Orchard, 299 for Mosaic and 300 for Slingshot. Each game has 300 cases. The verifier checks individual outcomes and metrics, including failures.

For offline replay, replace `--published` with the path to the `upgrade/` directory extracted from `trinkle-games.zip`. [New experiments](docs/game-evaluation.md) draw fresh cases and can produce different scores.

## Fresh test

We froze the [controllers](https://github.com/CoreSheep/trinkle/commit/d5a130b8122efcd2db8a95d920482651bb9125f3), then committed the [protocol and 1,000 random seeds](https://github.com/CoreSheep/trinkle/commit/41bc1ebd2dd718764af2edc54fa016e0066bf3bf) before scoring. Each seed has one result in [the log](validation/holdout.jsonl), including failures. The draw excludes development seeds and the [earlier evaluation](validation/results.json). The policies receive no seed or test records.

| Task | Standard starts | Shifted starts |
|---|---|---|
| 01–05 | 100 per task, independent X/Y offsets up to 12 mm | 20 per task, up to 20 mm with at least one coordinate beyond 12 mm |
| 06 | 100 pen offsets within ±1 mm along the barrel | 100 offsets between 1 and 4 mm on either side |
| 07 | 100 ALE resets, 25% sticky actions | 100 seeds with random legal paddle movements before serving |

The log records actual starting offsets in mm, or paddle center in pixels for Atari. The shifted Atari sample covered 39 paddle positions. [Tests](tests/test_holdout.py) reconstruct each robot start from its seed and check for repeated positions. Atari keeps its fixed wall and default start in the standard test. Pre-serve moves count against the frame budget.

### What counts as a pass

- **01–05** use RGB, calibrated cameras and geometric inverse kinematics. The arms must place the letters, recover J four times, turn one layer, put both pens in the cup or dock the earbud and close the case. The disturbance path stays fixed. The [case model](src/trinkle/tasks/tabletop/docking.py) has a short-range magnetic seat.
- **06** requires a 360° ±6° spin, thumb support, contact with every finger and a stable catch. The [timed controller](src/trinkle/tasks/pen/hand.py) moves the joints of a fixed-wrist hand. The balanced pen moves through contact.
- **07** requires 108 unique bricks cleared and 432 points within 54,000 frames on the first wall of `ALE/Breakout-v5`. The [controller](src/trinkle/tasks/gym/brick_policy.py) uses RGB at every frame. ALE handles collisions, scoring and the five lives.

**Four failures.** Two standard Atari runs timed out at 107/108 bricks. Two shifted pen trials failed at +3.933 and +3.962 mm. All four remain in the denominators.

The tests cover these simulation settings. Camera changes, arbitrary layouts and physical robots remain untested. Once a test informs a policy change, draw a new split for the next evaluation.

## Second independent draw

The [second sample](https://github.com/CoreSheep/trinkle/releases/tag/validation-v2) used the same controllers and schedule on disjoint seeds. Its plan pins the earlier source layout. From the parent of your checkout, use a separate directory for the matching tag.

```sh
git clone --branch validation-v2 --depth 1 https://github.com/CoreSheep/trinkle.git trinkle-v2
cd trinkle-v2
curl -fL --retry 2 -o results.zip https://github.com/CoreSheep/trinkle/releases/download/validation-v2/trinkle-validation-v2.zip
echo '68e8b8679fc1f7c0265bc29328cf2434c9f26aa067d2c8f5e4e4b2f223242330  results.zip' | shasum -a 256 -c - &&
  python3.12 -m zipfile -e results.zip .
d=trinkle-validation-v2
(cd "$d" && shasum -a 256 -c SHA256SUMS)
python3 verify.py --replay "$d/replay.jsonl" --fresh "$d/fresh-plan.json" "$d/fresh.jsonl"
```

To simulate the same cases on Apple Silicon, continue in that checkout. A successful `cmp` prints nothing.

```sh
./setup.sh
.venv/bin/python -m validation.holdout --plan trinkle-validation-v2/fresh-plan.json --out output/draw-v2.jsonl
cmp trinkle-validation-v2/fresh.jsonl output/draw-v2.jsonl
```

The new sample passed 698/700 standard and 295/300 shifted cases. All four failed pen starts were between +3.92 and +3.99 mm. Three Atari runs timed out at 106 or 107 bricks. This measures sensitivity to the sampled starts with frozen policies. It does not measure the effect of automated optimization.

## Run locally

Use an Apple Silicon Mac with Xcode Command Line Tools, Git, uv and FFmpeg. Setup installs the package and pinned dependencies for Python 3.12, then fetches the robot models. Task 05 requires Luna V3. If its download is unavailable, `./setup.sh --no-luna` supports individual runs of the other tasks. Use a new replay filename each time. The runner refuses to overwrite an existing log.

```sh
./setup.sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m validation.holdout --out output/replay.jsonl
python3 verify.py --replay output/replay.jsonl
.venv/bin/python -m validation.bench
```

The [original plan](validation/plan.json) still pins the controllers and simulator inputs. Four controllers moved into `src/trinkle/tasks/` with identical file hashes. A [separate manifest](validation/replay.json) pins the framework and adapters used for replay. The `--replay` check compares the entire new log with the published log byte for byte, including failures.

For another random draw with the frozen policies, use a new pair of filenames. Save the plan before evaluating.

```sh
.venv/bin/python -m validation.holdout --plan output/new.json --draw
.venv/bin/python -m validation.holdout --plan output/new.json --out output/new.jsonl
```

### Check policy selection separately

Exercise the [selection and test workflow](docs/feedback.md#selection-and-evidence) with local rules only.

```sh
.venv/bin/python -m validation.split_check --workers 4 --out output/split-check
```

Each task receives a fixed rule edit, five training cases, four reserved confirmation cases, four validation cases and ten test cases. The check freezes all seven selections before testing any. Its test seeds change on every run. Only the pen edit was accepted in the released check. Its mean score fell on the four validation cases and rose on the ten test cases. Pass counts stayed the same. These small batches check the workflow and cannot establish a performance gain.

### Check the framework extensions together

Run from a checkout with the simulation setup above. These checks use no provider credentials. Use new output paths for every run.

```sh
.venv/bin/python -m unittest discover -s tests -p test_framework_integration.py -v
.venv/bin/python -m trinkle eval examples.cartpole:task --seeds 150020,150021 --workers 2
.venv/bin/python -m trinkle optimize examples.level_design:task --agent examples.level_design:coach \
  --rounds 2 --seed 19 --train-size 16 --validation-size 16 --test-size 32 \
  --defer-test --out output/tutorial
.venv/bin/python -m trinkle test examples.level_design:task --run output/tutorial
```

The [integration tests](tests/test_framework_integration.py) compare parallel and serial CartPole episodes, including deliberate failures. They also replay both policies from the frozen level-design test and compare every trial. The [worker benchmark](docs/batch.md#worker-scaling-on-apple-m4-pro) measures local timing separately.

For full local coverage, run Docker and install the optional dependencies below after `./setup.sh`. The SDK tests use local endpoints. No paid calls are required. Check the [headless image](docs/feedback.md#headless-linux) with networking disabled. The [three game experiments](docs/game-evaluation.md) have a separate archive and replay command.

```sh
uv pip install --python .venv/bin/python 'pettingzoo[classic]==1.28.0' -e '.[openai-sdk,claude-sdk]'
docker pull python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
TRINKLE_TEST_DOCKER=1 .venv/bin/python -m unittest discover -s tests -v
docker build -t trinkle:review .
docker run --rm --network none trinkle:review eval examples.cartpole:task --seeds 150020,150021 --workers 2
```

### Demos and earlier comparisons

The [videos](https://github.com/CoreSheep/trinkle/releases/tag/m4-demos-v1) use seed 40100, 4× playback and a 0.25× pen replay. The Atari overlay reports the original 99/100 test. The fresh standard test scored 98/100 on different seeds. [Source sizes](validation/policy_sizes.py) include comments, whitespace and shared helpers, excluding simulation, rendering, scoring and dependencies. The total counts shared code once.

The history cleanup changed commit IDs while preserving their file trees. The older pen controller now lives at `4bd77ba` (formerly `9f7381a`). The results archive includes a commit map.

The [paddle comparison](validation/aim-comparison.json) holds prediction and braking fixed. The [pen comparison](validation/results.json) uses the same offsets for both revisions. [Timings](validation/timing.json) include launch, simulation and scoring over five runs per command. Code changes happen between runs. We did not measure online learning or training speed.

```sh
./run.sh penspin --video --thumb-view
./run.sh all --seed 40100 --reactive --video
git show 4bd77ba:penspin.py > output/previous.py
.venv/bin/python -m validation.validate output/previous.py output/original-test
.venv/bin/python -m validation.compare_aim
```

## Neural comparison

For two standalone MuJoCo controls outside the seven demos, we ran [our existing code](src/trinkle/tasks/gym/control.py) on [Jiayi Weng’s 256 starts per task][starts] using EnvPool 1.4.0. Higher mean return is better. The SAC column uses [published neural scores][scores]. We downloaded no weights and ran no neural policy.

| Task | [Our return](validation/mujoco.csv) | Published SAC |
|---|---:|---:|
| InvertedPendulum-v5 | 1,000 | 1,000 |
| Reacher-v5 | −6.134 | −3.297 |

Use a separate environment for the reference versions.

```sh
uv run --no-project --python 3.12 --with-requirements validation/requirements-envpool.txt python -m validation.compare > output/mujoco.csv
```

## Credits

[Jiayi Weng’s Heuristic Learning](https://trinkle23897.github.io/learning-beyond-gradients/) inspired the workflow. Tasks 01–05 build on [INTACT-Zero](https://roboparty.github.io/INTACT-Zero/) and the [pinned scenes, policies and scorers](https://github.com/ZhiyaoWen999/intact-zero-5kb/tree/4a611fdd5a1fe1f1a2d8d29bc0f31a300db659f5). [code2policy](https://github.com/chingswy/code2policy) was a reference. Robot models come from [PiPER](https://github.com/google-deepmind/mujoco_menagerie/tree/main/agilex_piper) and [Gento Luna V3](https://docs.gentorobotics.ai/resources/downloads/).

[starts]: https://github.com/Trinkle23897/beating-neural-nets/blob/e474aa969ba603e232554e2f2ac97b1f5824fb5d/env/mujoco_eval.py
[scores]: https://github.com/Trinkle23897/beating-neural-nets/blob/e474aa969ba603e232554e2f2ac97b1f5824fb5d/results/mujoco11.csv
