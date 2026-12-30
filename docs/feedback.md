# Policy evaluation and optimization with Trinkle

The simulator owns resets, physics and scoring. An agent or a [team](agent-teams.md) edits a small policy **between** episodes. The agent never chooses actions during a rollout. Run these examples from the [checkout](../README.md#quick-start) with Python 3.12. After `./setup.sh`, activate the simulation environment with `source .venv/bin/activate`.

**Upgrading from Lenat or HL?** Reinstall from the checkout with `uv pip install -e .` and use `from trinkle import …` or `python -m trinkle`. Existing credentials still work. Trinkle checks `~/.config/trinkle/` first, then `~/.config/lenat/` and `~/.config/code-to-jepa/`. For custom endpoints, `TRINKLE_API_KEY` takes precedence over `LENAT_API_KEY` and `HL_API_KEY`.

## Try it offline

The [catch example](../examples/catch.py) starts by aiming at a moving object's current position. Its local coach uses the first miss to propose an intercept. No credentials or simulator packages are needed.

```sh
PYTHONPATH=src python -m trinkle optimize examples.catch:task --agent examples.catch:coach --rounds 1 --out output/catch
PYTHONPATH=src python -m trinkle eval examples.catch:task --policy output/catch/best.json --seeds 3,7,19
```

Use a new output directory for each experiment. Omit `--out` for an automatic directory under `output/trinkle/`. The standalone `eval` command never contacts a model.

## OpenAI on macOS

Use `OPENAI_API_KEY` or store one key in a private file outside the checkout. The environment variable takes precedence. This zsh prompt hides the key and keeps it out of shell history.

```zsh
mkdir -p ~/.config/trinkle
(umask 077; read -rs 'k?OpenAI API key: ' && [[ -n "$k" ]] && printf '%s\n' "$k" > ~/.config/trinkle/openai.key)
chmod 600 ~/.config/trinkle/openai.key
```

For a paid two-round run on simulated hardware, try the following command. Each round makes one API request with a separate output token limit.

```sh
python -m trinkle optimize penspin --agent openai --model gpt-6.3-astra \
  --rounds 2 --max-tokens 1400 --trials 3 --audit 5 --seed 15
```

The default policy is a JSON object of numeric expressions. A proposal can change one or more output fields. The interpreter supports arithmetic, comparisons, conditional expressions, `abs`, `min` and `max`. It rejects unknown names and invalid or out-of-range actions. Use `python -m trinkle init penspin` to see the defaults.

## Agent SDKs

Run the SDK on the same Mac or cloud VM as Trinkle. The provider runs the model. Trinkle sends the current policy and [development feedback](#selection-and-evidence) between trials, scores each edit in your simulator and keeps the audit separate. Each attempt starts a new single-turn session with tools disabled.

| Integration | Install in the active environment | Credential or private file under `~/.config/trinkle/` |
|---|---|---|
| [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) | `uv pip install -e '.[openai-sdk]'` | `OPENAI_API_KEY` or `openai.key` |
| [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/python) | `uv pip install -e '.[claude-sdk]'` | `ANTHROPIC_API_KEY` or `anthropic.key` |

Environment variables take precedence. For Claude, this zsh command stores a key for both `claude-sdk` and the direct `anthropic` API.

```zsh
mkdir -p ~/.config/trinkle
(umask 077; read -rs 'k?Claude API key: ' && [[ -n "$k" ]] && printf '%s\n' "$k" > ~/.config/trinkle/anthropic.key)
chmod 600 ~/.config/trinkle/anthropic.key
```

Choose one paid example. Replace `examples.catch:task` with `penspin` after installing the MuJoCo dependencies. Change the model ID if needed for your account.

```sh
python -m trinkle optimize examples.catch:task --agent openai-sdk --model gpt-5.4-mini \
  --rounds 2 --trials 6 --audit 16 --seed 15
python -m trinkle optimize examples.catch:task --agent claude-sdk --model claude-sonnet-4-6 \
  --rounds 2 --trials 6 --audit 16 --seed 15
```

The OpenAI runner disables tracing and requests `store=false`. The Claude SDK launches its bundled CLI in a temporary directory with session persistence disabled. Use `--agent claude` for a separately configured Claude Code CLI. Use `--agent anthropic` or `--agent openai` for direct HTTP requests without SDK dependencies.

### SDK retries

`openai-sdk` and `claude-sdk` allow two retries by default, for up to three attempts per proposal. Use `--retries 0` to disable retries or choose a value from 0 to 5. The Python equivalent is `sdk_agent(..., retries=2)`. Each attempt has its own `--timeout` in seconds and may incur charges.

- Trinkle retries connection failures, timeouts, HTTP 408, 409, 429 and temporary server errors (500, 502, 503, 504 and 529). It uses exponential backoff with jitter. When the SDK exposes a retry delay, Trinkle honors it up to 60 seconds and stops if the provider requests a longer wait.
- Authentication errors, insufficient credits and invalid policy output do not trigger retries. A rejected edit counts as a completed round.
- Retries reuse the same prompt. They never rerun the simulator or consume an extra optimization round. If all attempts fail, a single-agent run stops. A team continues with the remaining proposals. The last selected policy stays in `best.json` or `best.py`. No final audit is recorded for the interrupted run.

### Python example

```python
from pathlib import Path
from examples.catch import task
from trinkle import optimize
from trinkle.sdk import sdk_agent

agent = sdk_agent("openai-sdk", "gpt-5.4-mini", timeout=90, max_tokens=2048, retries=2)
result = optimize(task, agent, out=Path("output/sdk-catch"), rounds=2, seed=15)
print(result["decisions"], result["baseline_audit"], result["audit"])
```

Use a new output directory for each run. In a notebook with an active event loop, call `await asyncio.to_thread(optimize, task, agent, out=...)` after importing `asyncio`.

### SDK tests

Run the offline suite with `python -m unittest discover -s tests -p 'test_sdk*.py' -v`. Retry tests need only Python. With the optional SDKs installed, the suite also simulates an OpenAI rate limit and a Claude overload using a mock transport and a local streaming server. No API key is required.

[Live tests](../tests/live_sdk.py) are separate and **billable**. Choose one provider and run one task with `-k`. Use `test_catch` for the Python example, `test_jepa` for Task 01 or `test_mujoco` for Task 06. The robot tasks require the [simulation setup](../README.md#apple-silicon-setup-and-video-export).

```sh
TRINKLE_TEST_LIVE_SDK=openai-sdk python -m unittest discover -s tests -p live_sdk.py -k test_catch -v
TRINKLE_TEST_LIVE_SDK=claude-sdk python -m unittest discover -s tests -p live_sdk.py -k test_jepa -v
```

Omit `-k` and the test name to run all three tasks. Each live test runs two rounds with retries off, checks the frozen policy against its recorded hash and verifies that the baseline and selected policy share the same audit cases. Temporary files are removed afterward. A passing test confirms that the loop worked. It does not imply a higher success rate.

**Live validation.** Both SDKs completed two rounds each on the catch example and MuJoCo pen spin. Claude also completed Task 01 (Spell JEPA). These small runs check integration and are separate from the published evaluation.

## Complete Python policies

Install Docker and pull the [pinned image](../src/trinkle/sandbox.py) once. Run the orchestrator on a host with Docker access. This example lets the agent rewrite a complete Python module.

```sh
docker pull "$(python -c 'from trinkle.sandbox import IMAGE; print(IMAGE)')"
python -m trinkle init penspin --python --out output/launch.py
python -m trinkle optimize penspin --python --policy output/launch.py \
  --agent openai --model gpt-6.3-astra --rounds 2 --max-tokens 1400 \
  --trials 3 --audit 5 --seed 15 --out output/spin
python -m trinkle eval penspin --policy output/spin/best.py --seeds 40100,40101
```

Implement `act(obs)` and return a dictionary of all declared numeric actions. Helpers and `import math` are allowed. Each episode starts a new non-root container with a read-only filesystem, no network, no host mounts, and CPU, memory and time limits. It receives source and observations over standard input. Missing Docker stops Python execution. Never import generated policies on the host.

Keep policies heuristic. No neural networks, gradients, seed lookups or training data. The filters limit available operations and imports. Review arbitrary Python before adopting it since syntax checks cannot establish what an algorithm computes.

## Built-in tasks

Run `python -m trinkle list` to see the seven demos and two extra controls. Listing the [catalog](../src/trinkle/tasks/__init__.py) needs only Python. Each entry loads its simulator on demand and uses the same `Task` interface as a custom environment.

```python
from trinkle import evaluate
from trinkle.tasks import GROUPS, load

for name in GROUPS["all"]:
    print(name, evaluate(load(name), [40100]).summary())
```

`GROUPS["all"]` follows the demo order, 01–07. Use `load("pendulum")` or `load("reacher")` for the extra controls. Use `load("servo:task")` for a trusted local module like the example below.

| Task name | What a proposal controls |
|---|---|
| `jepa`, `tracking`, `cube`, `marker`, `airpods` | Corrections to the RGB planner's motor commands. The scorer retains control of final holds. |
| `penspin` | Launch speed and the two continuously advancing clocks for fingers and thumb. |
| `atari` | Paddle impact offset from RGB estimates and the original shot planner. ALE resolves collisions. |
| `pendulum`, `reacher` | Gymnasium actions given the observation and the original controller's suggestion. |

The full file implements the decision step exposed by the adapter. Physics, perception, the nominal planner and the success criteria stay in trusted code. The built-ins use standard starts. The [published shifted-start protocol](../REPRODUCE.md#fresh-test) stays separate.

## Bring your own simulator

Trinkle's core has no third-party dependencies. From the repository root, run `python -m pip install .` to install the `trinkle` package and CLI. Run `trinkle list` to check the installation. The built-in experiments require the source checkout and their simulation dependencies.

Save the following as `servo.py`. Each integer can identify a fixed test case or seed a simulation. Replace the single action with a reset and step loop for a multi-step environment.

```python
from trinkle import Output, Task, Trial, evaluate

def run(act, case):
    target = (-2.0, 0.0, 3.0)[case]
    error = abs(target - act(x=target)["position"])
    return Trial(error < 0.01, -error, {"error": error})

task = Task("servo", "Track x", ("x",), {"position": Output("0", -4, 4)},
            run, feedback=("error",))

if __name__ == "__main__":
    report = evaluate(task, [0, 1, 2], {"position": "x"})
    print(report.summary())
```

Run `python -m trinkle eval servo:task --seeds 0,1,2` for the default policy, or `python servo.py` for the changed rule. `Output` declares a default expression and inclusive bounds. `Trial` records a pass, a higher-is-better score and optional JSON metrics.

For automatic optimization, implement randomized resets for arbitrary seeds as in [catch.py](../examples/catch.py). Keep the seed, scoring state and ground truth outside the policy. Only load trusted local modules with `module:task` or `module:agent`.

```python
from trinkle import optimize
from trinkle.agents import api_agent
from examples.catch import task

agent = api_agent("openai", "gpt-6.3-astra", max_tokens=1024)
result = optimize(task, agent, out="output/online-catch", rounds=2, trials=4, audit=16)
print(result["audit"])
```

## Models and agents

Choose a [flagship model](../README.md#choose-a-model) or another model your account can access. Pass the provider as `--agent` and the model ID as `--model`.

| Agent | API | Credential |
|---|---|---|
| `openai` | Responses, with `store=false` | `OPENAI_API_KEY` or private file |
| `anthropic` | Claude Messages | `ANTHROPIC_API_KEY` or [private file](#agent-sdks) |
| `gemini` | Google Gemini GenerateContent | `GEMINI_API_KEY` |
| `deepseek` | DeepSeek Chat | `DEEPSEEK_API_KEY` |
| `zai` / `glm` | Z.ai / Zhipu mainland | `ZAI_API_KEY` / `GLM_API_KEY` |
| `kimi` | Moonshot Chat Completions | `MOONSHOT_API_KEY` |
| `minimax` | MiniMax Messages | `MINIMAX_API_KEY` |
| `chat` / `responses` | Compatible API at `--base-url` (HTTPS or localhost) | `TRINKLE_API_KEY` |

For an installed, authenticated CLI, use `--agent codex`, `claude`, `hermes` or `agy` (Antigravity). Omit `--model` to keep its default. Each call starts in a temporary directory. CLI agents run with local user permissions and their own configuration. Use only trusted installations. A custom agent is a callable that takes one prompt and returns policy text.

OpenAI was tested live with MuJoCo. The other providers have offline tests. A successful local test does not confirm a cloud account's model access or quota.

### Kimi, MiniMax and Gemini

Set the environment variable for your chosen provider. Alternatively, save one key per file under `~/.config/trinkle/` with mode `600` and your user as the owner. Use `moonshot.key`, `minimax.key` or `gemini.key`. Environment variables take precedence.

Each example makes one paid request using the small [catch task](../examples/catch.py). Choose one and replace the model ID if needed. The built-in agents select the endpoint and extract the final policy text automatically.

**[Kimi](https://platform.kimi.ai/docs/get-your-api-key)** uses Moonshot's international Chat Completions API with `MOONSHOT_API_KEY`.

```sh
python -m trinkle optimize examples.catch:task --agent kimi --model kimi-k3.1-pro --rounds 1 --max-tokens 8192
```

**[MiniMax](https://platform.minimax.io/docs/api-reference/text-chat-anthropic)** uses the international Messages API with `MINIMAX_API_KEY`.

```sh
python -m trinkle optimize examples.catch:task --agent minimax --model MiniMax-M4 --rounds 1 --max-tokens 8192
```

**[Gemini](https://ai.google.dev/api/generate-content)** uses Google's Gemini Developer API with `GEMINI_API_KEY`.

```sh
python -m trinkle optimize examples.catch:task --agent gemini --model gemini-4-carbon --rounds 1 --max-tokens 8192
```

Check `events.jsonl` in the printed run directory. An `accept` or `reject` means the simulator scored a proposed change. An `invalid` decision means the proposal could not be used. To try the MuJoCo example after setup, replace `examples.catch:task` with `penspin`.

The Python API uses the same credentials and model IDs.

```python
from trinkle.agents import api_agent

agent = api_agent("kimi", "kimi-k3.1-pro", max_tokens=8192)
```

## Selection and evidence

Compare agents on the same validation cases. Run the independent test once, after choosing a run. This example uses a local coach and needs no credentials.

```sh
python -m trinkle optimize examples.catch:task --agent examples.catch:coach \
  --rounds 2 --seed 15 --train-size 12 --validation-size 8 --test-size 32 \
  --defer-test --out output/catch-selection
# Inspect summary.json. Run the next command only for your chosen experiment.
python -m trinkle test examples.catch:task --run output/catch-selection
```

| Stage | Cases | What uses the results |
|---|---|---|
| Training | `--train-size` (default 4), reused across rounds | The agent sees aggregate scores, up to four examples with allowed metrics and the last two attempts. |
| Confirmation | A fresh `--validation-size` batch per round (default 4) | A training win must also beat the incumbent on this batch. The agent can infer acceptance but receives no confirmation scores or seeds. |
| Validation | One more `--validation-size` batch | Compare the initial and frozen policies. Hold the seed, task and validation size fixed across runs for a common comparison. |
| Test | `--test-size` (default 8), drawn after selection | Compare the chosen run with its own baseline once. No model is called. |

An edit must keep all previous passes on each paired batch and increase pass count or, at equal count, mean score. A rejected or invalid edit leaves the incumbent intact. Validation and test scores never change that choice. Invalid actions in either final comparison count as failures and make the corresponding mean unavailable.

By default, the test follows validation immediately. In Python, use `optimize(..., defer_test=True)` and later `from trinkle import run_test` and `run_test(task, out=...)`. The legacy `--trials` sets both training and validation batch sizes unless you override `--validation-size`. The legacy `--audit` is an alias for `--test-size`.

**Avoid leakage.** Each stage uses a separate seed range. For tasks where two IDs can produce the same scene, provide a deterministic `Task(case_group=...)` function that maps a seed to a hashable scenario ID, such as a layout family. Trinkle rejects repeated groups within a run and stops if it cannot sample enough. Without that function only seed IDs are distinct. Keep evaluation criteria and grouping fixed. A test used to guide edits becomes development data.

**Inspect the evidence.** `plan.json` records training (`development`), confirmation and validation IDs. `events.jsonl` records decisions. `selection.json` pins the plan and policy files before validation. `summary.json` reports paired passes, gains and losses with `test` set to null until testing. `freeze.json` reserves the random test IDs once per run directory, independently of `--seed`. `audit.json` stores the detailed test. The summary retains `baseline_audit` and `audit` for older readers.

[Run independent cases in parallel](parallel-selection.md) with `--workers`. After an interruption, [resume the reserved test](resume.md) with `test --resume`. Trinkle checks file hashes and the task declaration. Keep the run directory, code and dependencies intact. The checks cannot detect undeclared simulator or scorer changes or prevent testing a copy of the directory.

## Headless Linux

The [Dockerfile](../Dockerfile) runs CPU simulations and rule policies on a Linux host. The remote model proposes edits while the host scores them. These commands run offline after the build.

```sh
docker build -t trinkle .
docker run --rm --network none trinkle eval penspin --seeds 40100
docker run --rm --network none trinkle eval atari --seeds 40100
```

For remote optimization, inject the provider variable at runtime using your cloud secret manager and persist `/app/output` on a volume writable by UID 65534. The image excludes the checkout's secrets, test logs and scene assets. For tasks 01–05, supply the prepared `sim/` directory at `/app/sim` read-only. For complete Python policies, run the orchestrator directly on a Docker-capable VM. Keep the Docker socket out of containers.

### Pin a custom task revision

Use a revision when a simulator, scorer, grouping rule or dataset could change before a deferred test. For example, publish a manifest of code, dependency and scene hashes with your task and recompute it whenever those inputs change.

```python
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

manifest = Path(__file__).with_name("experiment-manifest.json")
task = replace(task, revision=sha256(manifest.read_bytes()).hexdigest())
```

Trinkle records the revision in the frozen plan and checks it before reserving test cases. The agent does not receive this field. Authors control what the revision covers. An unchanged label cannot detect changes to files outside the manifest.
