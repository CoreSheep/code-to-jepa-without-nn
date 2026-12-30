# 🍏 Trinkle

**A General Multi-Agent Framework for Heuristic Learning** · [v0.2.0](https://github.com/CoreSheep/trinkle/releases/tag/v0.2.0)

Use one agent or a [team of agents](docs/agent-teams.md) to improve policy code between trials. Agents can propose edits in parallel and challenge each other’s ideas. [Your simulator](docs/feedback.md#bring-your-own-simulator) scores the results.

[**84-second reel**][reel] · [4K downloads][videos] · [Three new games](#three-game-policy-experiments) · [Trial log](validation/holdout.jsonl) · [Reproduce](REPRODUCE.md) · [Architecture](#architecture-design) · [Quick start](#quick-start)

Six MuJoCo tasks and Atari Breakout share **16.47 KiB of policy code**. The policies passed **996/1,000** original trials and **[993/1,000 on a new draw][validation-v2]** without neural networks or gradient descent.

[<img src="docs/demos/01-spell-jepa.webp" width="25%" alt="01 · Spell JEPA">][01][<img src="docs/demos/02-restore-j.webp" width="25%" alt="02 · Restore J after a disturbance">][02][<img src="docs/demos/03-turn-cube.webp" width="25%" alt="03 · Turn a cube layer">][03][<img src="docs/demos/04-pens-in-cup.webp" width="25%" alt="04 · Place two pens in a cup">][04]
[<img src="docs/demos/05-dock-earbud.webp" width="33.33%" alt="05 · Dock an earbud and close the case">][05][<img src="docs/demos/06-pen-spin.webp" width="33.33%" alt="06 · Spin and catch a pen">][06][<img src="docs/demos/07-atari.webp" width="33.33%" alt="07 · Clear 108 Atari bricks">][07]
[<img src="docs/demos/08-orchard.webp" width="33.33%" alt="08 · Merge fruit tiles in Orchard">][08][<img src="docs/demos/09-mosaic.webp" width="33.33%" alt="09 · Clear rows in Mosaic">][09][<img src="docs/demos/10-slingshot.webp" width="33.33%" alt="10 · Aim and catch in Slingshot">][10]

## Architecture Design

Run Trinkle and your simulator locally or on a [cloud VM](docs/feedback.md#headless-linux). Each agent can use a different CLI, [agent SDK](docs/feedback.md#agent-sdks) or [model API](#choose-a-model). Trinkle scores proposals on the same training cases and sends only the top eligible edit to confirmation. The policy stays fixed during each trial.

![Trinkle sends training feedback to one or more agents, ranks their proposals, confirms the finalist and freezes the selected policy before validation and testing.](docs/architecture.svg)

The [automated loop](docs/feedback.md#selection-and-evidence) requires an edit to improve both training and fresh confirmation results while preserving every pass in those comparisons. Compare frozen policies on validation cases, then test the chosen run once. Agents receive only training feedback.

For the seven demos, I guided the edits in chat.

Built entirely with **GPT-6.3 Astra (Extra High)** in Codex.<br>
Inspired by Jiayi Weng’s blog post [*Beating Neural Nets with Code*][weng].

## Experimental Results and Demos for Seven Tasks

| # | Task | [Policy Size](validation/policy-sizes.json) | Standard Starts | Shifted Starts | Demo |
|---|---|---:|---:|---:|---|
| 01 | Spell JEPA | 1.75 KiB | 100/100 | 20/20 | [MP4][01] |
| 02 | Restore J after four disturbances | 3.68 KiB | 100/100 | 20/20 | [MP4][02] |
| 03 | Turn a cube layer 90° | 1.62 KiB | 100/100 | 20/20 | [MP4][03] |
| 04 | Put two pens in a cup | 1.46 KiB | 100/100 | 20/20 | [MP4][04] |
| 05 | Dock an earbud and close the case | 1.22 KiB | 100/100 | 20/20 | [MP4][05] |
| 06 | Spin a pen 360° and catch it | 5.15 KiB | 100/100 | 98/100 | [MP4][06] |
| 07 | Clear all 108 Atari bricks | 5.18 KiB | 98/100 | 100/100 | [MP4][07] |

[Shifted starts](REPRODUCE.md#fresh-test) move objects farther from their usual positions or vary the paddle position. The demos use a separate seed.

The table shows the [original experiment](validation/plan.json). Replaying it reproduced [every trial](validation/holdout.jsonl), including four failures. On [1,000 new seeds][validation-v2], the same policies passed 698/700 standard and 295/300 shifted trials. Four shifted pen spins failed and three Atari runs timed out.

## Three Game Policy Experiments

We compared the previous winners with revised rules on **900 new games**. The selected policies passed **895/900** cases, up from **881/900** on the same starts. These games are separate from the seven tasks above.

| Game | Goal | Previous | Selected | Demo |
|---|---|---:|---:|---|
| [08 Orchard](validation/arcade/orchard.json) | Merge tiles to reach 384 in 160 moves | 289/300 | **296/300** | [MP4][08] |
| [09 Mosaic](validation/arcade/mosaic.json) | Clear 22 rows and finish 60 drops | 292/300 | **299/300** | [MP4][09] |
| [10 Slingshot](validation/arcade/slingshot.json) | Hit six targets and catch seven returns | 300/300 | **300/300** | [MP4][10] |

Each game used 128 training and 128 validation cases. We froze all three policies before drawing the tests. The revised rules won 18 previously lost games and lost four previously won games. [Replay these scores](REPRODUCE.md#replay-the-three-games) · [Run a new experiment](docs/game-evaluation.md) · [Videos and trial logs][arcade]

## Policy Improvements and Runtime Benchmarks

- **Shot Selection in Atari Breakout** — Choosing where the ball hits the paddle raised clears from [75 to 99](validation/aim-comparison.json) on the 100 seeds behind the video’s 99% label. The median frame count fell 37% in the 74 games both versions cleared.
- **Thumb Coordination in Pen Spinning** — Coordinating the thumb lift and catch raised success from [78 to 98](validation/results.json) on 100 paired starts within ±4 mm.
- **Simulation Runtime** — A headless rerun on an M4 Pro took [0.40 s for the pen, 1.59 s for Atari and 12.20 s for all seven](validation/timing.json). These medians exclude editing and rendering.

On [two separate MuJoCo tasks](REPRODUCE.md#neural-comparison), our controllers matched the published neural baseline on one and trailed on the other. We did not benchmark online learning speed.

## Simulation Environments and Control Rates

The six robotics tasks run in [MuJoCo 3.4.0][mujoco]. Gymnasium runs Atari through the Arcade Learning Environment (ALE).

| Tasks | Setup | Simulation step | Policy input | Control rate |
|---|---|---|---|---|
| **01–04** | Two AgileX PiPER arms | 1 ms (1,000 Hz) | 320 × 240 RGB | 50 Hz |
| **05** | Gento Luna V3, two arms | 1 ms (1,000 Hz) | 320 × 240 RGB | 50 Hz |
| **06** | Five fingers, 21 joints, fixed wrist | 0.25 ms (4,000 Hz) | Elapsed time | 500 Hz |
| **07** | `ALE/Breakout-v5` | One game frame | 160 × 210 RGB | Every frame |

Tasks 01, 03, 04, and 05 use one camera frame per trial. [Task 02](src/trinkle/tasks/tabletop/tracking.py) checks for motion at 10 Hz while waiting for J to settle. In [task 06](src/trinkle/tasks/pen/hand.py), the controller moves the fingers. MuJoCo computes the pen's motion from gravity and contact.

Rates are per second of simulated time. The [Apple Metal renderer](studio/) exports replays at 3840 × 2160 and 60 fps.

## Quick Start

```sh
git clone https://github.com/CoreSheep/trinkle.git
cd trinkle
```

[**Custom simulators**](docs/feedback.md#bring-your-own-simulator) · [**Multi-agent teams**](#multi-agent-optimization) · [**Models and agents**](#choose-a-model) · [**Python isolation**](docs/feedback.md#complete-python-policies) · [**Headless Linux**](docs/feedback.md#headless-linux) · [MIT License](LICENSE)

The package lives in [`src/trinkle/`](src/trinkle/). In a Python 3.12 virtual environment, run `python -m pip install -e .` to develop locally. Repeat this step if your editable install predates the move to `src/`. The simulation setup below installs the package for you.

To [try Trinkle offline](docs/feedback.md#try-it-offline) without installing anything, run this from the repository root.

```sh
PYTHONPATH=src python -m trinkle eval examples.catch:task --seeds 3,7,19
```

### Apple Silicon Setup and Video Export

Requires Xcode Command Line Tools, `uv` and FFmpeg.

```sh
python3 verify.py                  # Check the recorded results offline
./setup.sh
./run.sh all --reactive
./run.sh penspin --studio          # Open an interactive replay
./run.sh all --reactive --video    # Export 4K at 60 fps
```

### Evaluate a Policy Locally

**Local evaluation needs no API key.**

```sh
.venv/bin/python -m trinkle list
.venv/bin/python -m trinkle eval penspin --seeds 40100,40101
```

To [evaluate a batch in parallel](docs/batch.md), add `--workers 4` to `eval`. The same option works for [selection and testing](docs/parallel-selection.md). If a frozen test stops, [resume the original draw](docs/resume.md) with `test --resume`.

Try [CartPole with Gymnasium](docs/gymnasium.md), [turn-based play with PettingZoo](docs/pettingzoo.md) or [level design with an offline coach](docs/level-design.md).

### Choose a Model

Choose a model your account can access and set the API key for that row. These flags call the hosted APIs directly. You can also use an [agent SDK](#agent-sdks) or [CLI](docs/feedback.md#models-and-agents).

#### Closed-Weight Models

| Flagship model | `--agent` | `--model` | API key variable |
|---|---|---|---|
| [OpenAI GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra) | `openai` | `gpt-6.3-astra` | `OPENAI_API_KEY` |
| [Anthropic Claude Fable 5.2](https://platform.claude.com/docs/en/models/fable-5-2/overview) | `anthropic` | `claude-fable-5-2` | `ANTHROPIC_API_KEY` |
| [Google Gemini Carbon](https://ai.google.dev/gemini-api/docs/models/gemini-4-carbon) | `gemini` | `gemini-4-carbon` | `GEMINI_API_KEY` |

#### Open-Weight Models

| Flagship model | `--agent` | `--model` | API key variable |
|---|---|---|---|
| [DeepSeek V4 Pro](https://api-docs.deepseek.com/quick_start/pricing/) | `deepseek` | `deepseek-v4-pro` | `DEEPSEEK_API_KEY` |
| [Z.ai GLM-5.4](https://docs.z.ai/guides/overview/overview) | `zai` | `glm-5.4` | `ZAI_API_KEY` |
| [Zhipu GLM-5.4 (mainland China)](https://docs.bigmodel.cn/cn/guide/start/quick-start) | `glm` | `glm-5.4` | `GLM_API_KEY` |
| [Moonshot Kimi K3.1 Pro](https://platform.kimi.ai/docs/models) | `kimi` | `kimi-k3.1-pro` | `MOONSHOT_API_KEY` |
| [MiniMax M4](https://platform.minimax.io/docs/guides/text-generation) | `minimax` | `MiniMax-M4` | `MINIMAX_API_KEY` |

### Run the Optimization Loop

For example, set `MOONSHOT_API_KEY` and run two rounds with Kimi. To switch providers, change `--agent`, `--model` and the key. Each built-in agent selects its own endpoint.

```sh
.venv/bin/python -m trinkle optimize penspin --agent kimi --model kimi-k3.1-pro --rounds 2 --max-tokens 8192
```

Trinkle saves the policy, decisions and paired scores in `output/trinkle/`. When comparing agents, [defer the test](docs/feedback.md#selection-and-evidence) with `--defer-test` until you have chosen a run on validation results.

[OpenAI setup](docs/feedback.md#openai-on-macos) · [Kimi, MiniMax and Gemini examples](docs/feedback.md#kimi-minimax-and-gemini) · [Use Codex, Claude Code, Hermes or Antigravity](docs/feedback.md#models-and-agents)

### Multi-Agent Optimization

Run different models or local functions in parallel. Turn on peer challenges to let each agent propose a better version of another agent’s policy. Trinkle compares candidates on the same training cases and sends one finalist to fresh confirmation.

Try the [two-agent example](examples/catch-team.json) without an API key.

```sh
PYTHONPATH=src python -m trinkle optimize examples.catch:task --team examples/catch-team.json --rounds 1 --seed 15
```

[Experimental team memory](docs/agent-teams.md#team-memory) lets agents revisit earlier drafts and test how they search. It defaults to off. Our [controlled comparison](validation/memory-results.md) found fewer repeated drafts on two tasks and no reliable improvement in pass rate or time to target.

[Configure a team](docs/agent-teams.md) · [Mix models](docs/agent-teams.md#mix-models) · [Python API](docs/agent-teams.md#python-api)

### Agent SDKs

Install both [agent SDKs](docs/feedback.md#agent-sdks) on the machine running Trinkle. Set your provider’s API key and choose one of the two paid examples.

```sh
uv pip install --python .venv/bin/python -e '.[openai-sdk,claude-sdk]'

# OpenAI Agents SDK
.venv/bin/python -m trinkle optimize examples.catch:task --agent openai-sdk --model gpt-5.4-mini --rounds 2

# Claude Agent SDK
.venv/bin/python -m trinkle optimize examples.catch:task --agent claude-sdk --model claude-sonnet-4-6 --rounds 2
```

Both SDKs [retry transient failures](docs/feedback.md#sdk-retries) up to twice per proposal. Set `--retries 0` to disable retries.

## Limitations and Future Work

[Future development spec](docs/future-development.md) · Evaluation, simulator adapters and scaling beyond one machine.

1. **Generalization to Real Robots**<br>
   We've tested a narrow range of disturbances. In both experiments, every failed spin began with the pen almost 4 mm off center. Real robots also face changes in friction, lighting, and camera position. I want to keep testing and refining the code under those conditions. My bet is that fast iteration with a strong LLM could give code-based policies an edge over neural policies.

2. **Measuring Online Learning Efficiency**<br>
   Now that the agent can test its own edits, I want to measure how many trials and how much time it takes to improve a policy. I think the speed and efficiency of that loop will determine how far heuristic AGI can go. I'm optimistic.

3. **Outlook for Coding Agents**<br>
   **The era of coding agents as policy optimizers is here.**

## References

- Jiayi Weng · [*Beating Neural Nets with Code*][weng]
- Google DeepMind · [MuJoCo][mujoco]
- Junhan Sun · [Five JEPA tasks on X][junhan]

<a id="citation"></a>

## Citing Trinkle

Li, J. (2026). *Trinkle: A general multi-agent framework for heuristic learning* (Version 0.2.0) [Computer software]. GitHub. [https://github.com/CoreSheep/trinkle](https://github.com/CoreSheep/trinkle)

[BibTeX](docs/citation.bib) · [CSL-JSON](docs/citation.json) · [CITATION.cff](CITATION.cff)

```bibtex
@software{li2026trinkle,
  author    = {Li, Jiufeng},
  title     = {{Trinkle: A General Multi-Agent Framework for Heuristic Learning}},
  year      = {2026},
  version   = {0.2.0},
  publisher = {GitHub},
  url       = {https://github.com/CoreSheep/trinkle}
}
```

[junhan]: https://x.com/DavidSunok47/status/2135715950850867289?s=20
[weng]: https://trinkle23897.github.io/beating-neural-nets/#en
[mujoco]: https://github.com/google-deepmind/mujoco
[validation-v2]: https://github.com/CoreSheep/trinkle/releases/tag/validation-v2
[videos]: https://github.com/CoreSheep/trinkle/releases/tag/m4-demos-v1
[reel]: https://github.com/CoreSheep/trinkle/releases/download/m4-demos-v1/all-seven.mp4
[01]: https://github.com/CoreSheep/trinkle/releases/download/m4-demos-v1/01-spell-jepa.mp4
[02]: https://github.com/CoreSheep/trinkle/releases/download/m4-demos-v1/02-restore-j.mp4
[03]: https://github.com/CoreSheep/trinkle/releases/download/m4-demos-v1/03-turn-cube.mp4
[04]: https://github.com/CoreSheep/trinkle/releases/download/m4-demos-v1/04-pens-in-cup.mp4
[05]: https://github.com/CoreSheep/trinkle/releases/download/m4-demos-v1/05-dock-earbud.mp4
[06]: https://github.com/CoreSheep/trinkle/releases/download/m4-demos-v1/06-pen-spin.mp4
[07]: https://github.com/CoreSheep/trinkle/releases/download/m4-demos-v1/07-atari.mp4
[arcade]: https://github.com/CoreSheep/trinkle/releases/tag/arcade-v1
[08]: https://github.com/CoreSheep/trinkle/releases/download/arcade-v1/08-orchard.mp4
[09]: https://github.com/CoreSheep/trinkle/releases/download/arcade-v1/09-mosaic.mp4
[10]: https://github.com/CoreSheep/trinkle/releases/download/arcade-v1/10-slingshot.mp4

---

Named in tribute to Jiayi Weng ([@Trinkle23897](https://x.com/Trinkle23897)).
