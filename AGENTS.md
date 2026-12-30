# Working on Trinkle

Keep code and docs in English. Use Python 3.12. Install the package with `python -m pip install -e .` or run `./setup.sh` for Apple Silicon simulations.

## Design

- Start with a working local example, then extract what a second task actually needs. Keep public APIs small, imports lazy and `./run.sh` compatible.
- A trusted [Task](src/trinkle/eval.py) owns resets, observations and scoring. Share one rollout across evaluation, playback and replay. Register built-ins in `src/trinkle/tasks/__init__.py`. See [catch](examples/catch.py).
- Keep model providers independent of simulators. Agents propose code between trials. During a trial, use fixed heuristics without neural inference, gradient descent or seed lookups.
- Send only training feedback. Rank team proposals on the same starts, confirm one finalist on fresh cases and freeze before validation. Test the chosen run once. Report losses alongside gains.
- Run generated Python only in the [Docker sandbox](src/trinkle/sandbox.py). Keep keys outside the repo and runs under `output/`.

## Delivery

- Use `<type>/<kebab-case>` branches and `<type>: <imperative summary>` commits. Types are `feat`, `fix`, `refactor`, `test`, `docs`, `ci` and `chore`.
- Test each feature branch, then the combined changes on an integration branch. Run `python3 verify.py` and `TRINKLE_TEST_DOCKER=1 .venv/bin/python -m unittest discover -s tests -v` without API keys.
- Preserve published controllers, the `sim/` pin and evidence. After structural changes, [replay the plan](REPRODUCE.md#run-locally) and compare the full log with `python3 verify.py --replay output/replay.jsonl`. Evaluate changed controllers separately.
- Explain the change and any fixes in the PR. Include commands, results, skips and sanitized evidence. Verify CI on the latest commit before merging.
