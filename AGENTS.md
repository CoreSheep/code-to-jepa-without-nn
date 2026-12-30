# Working on this repository

- Keep code and docs in English. Use Python 3.12. Run `./setup.sh` on Apple Silicon for the built-in simulations.
- Start with `trinkle/eval.py`. A trusted `Task` resets and scores the environment. The policy sees only declared observations. Follow `examples/catch.py` for a custom environment.
- Register built-ins in `trinkle/tasks/__init__.py`. Each adapter in `tabletop/`, `pen/` or `gym/` shares one rollout between evaluation, `studio/` playback and `validation/` replay. Keep simulator imports lazy.
- Keep controllers heuristic. No neural inference, gradient descent, seed lookups or model calls during a trial. Agents propose changes **between** runs.
- Keep generated Python in `trinkle/sandbox.py`'s disposable Docker worker. Never import it on the host. Keep keys outside the repo and runs under `output/`.
- Feed only training metrics to agents. Require fresh confirmation, freeze before validation and reserve the independent test for the chosen run. Keep published results out of prompts.
- Use `<type>/<kebab-case>` branches and `<type>: <imperative summary>` commits. Use `feat`, `fix`, `refactor`, `test`, `docs`, `ci` or `chore`. Test each feature branch, then run the combined suite on a separate integration branch before review.
- Keep the published controllers, `sim/` pin and `validation/` evidence intact. A changed controller needs its own evaluation. Preserve `./run.sh`.
- Run `python3 verify.py` and `.venv/bin/python -m unittest discover -s tests -v`. Set `TRINKLE_TEST_DOCKER=1` for [isolated policy tests](docs/feedback.md#complete-python-policies). Tests need no API key. After a structural change, [rerun the published plan](REPRODUCE.md#run-locally) and compare the entire log with `python3 verify.py --replay output/replay.jsonl`.
- Describe the change and any bug fixes in each pull request. Attach test commands and results, note skipped checks and link sanitized evidence. Verify both Portable unit tests and Simulator adapters on the latest revision before merging.
