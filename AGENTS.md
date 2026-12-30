# Working on this repository

- Keep code and docs in English. Use Python 3.12. Run `./setup.sh` on Apple Silicon for the built-in simulations.
- Start with `hl/eval.py`. A trusted `Task` resets and scores the environment. The policy sees only declared observations. Add adapters in `hl/tasks.py` or follow `examples/catch.py`.
- Keep controllers heuristic. No neural inference, gradient descent, seed lookups or model calls during a trial. Agents propose changes **between** runs.
- Keep generated Python in `hl/sandbox.py`'s disposable Docker worker. Never import it on the host. Keep keys outside the repo and runs under `output/`.
- Use development cases for edits. Require fresh confirmation. Freeze before the final audit. Never feed audit or published test data into proposals.
- Keep the published controllers, `sim/` pin and `validation/` evidence intact. A changed controller needs its own evaluation. Preserve `./run.sh`.
- Run `python3 verify.py` and `.venv/bin/python -m unittest discover -s tests -v`. Set `HL_TEST_DOCKER=1` for [isolated policy tests](docs/feedback.md#complete-python-policies). Tests need no API key.
