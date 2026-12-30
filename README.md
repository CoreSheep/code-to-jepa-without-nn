# Lenat

**A General Framework for Heuristic Learning**

Coding agents use feedback from [your simulator](docs/feedback.md#bring-your-own-simulator) to revise policy code between trials. We started with robotics and games.

[**Watch the 84-second demo**][reel] · [4K downloads][videos] · [Trial log](validation/holdout.jsonl) · [Reproduce the results](REPRODUCE.md) · [Architecture](#architecture-design) · [Quick start](#quick-start)

Our policies passed **996 of 1,000 held-out trials** across six MuJoCo tasks and Atari Breakout. They use **16.47 KiB of code** and run without neural networks or gradient descent.

[![Robot arms spelling JEPA, a five-finger pen spin and an Atari brick clear](docs/preview.webp)][videos]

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

We froze the policies and [committed 1,000 fresh seeds](validation/plan.json) before scoring. The [trial log](validation/holdout.jsonl) records two failed pen spins and two Atari timeouts with one brick left.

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

Tasks 01, 03, 04, and 05 use one camera frame per trial. [Task 02](lenat/tasks/tabletop/tracking.py) checks for motion at 10 Hz while waiting for J to settle. In [task 06](lenat/tasks/pen/hand.py), the controller moves the fingers. MuJoCo computes the pen's motion from gravity and contact.

Rates are per second of simulated time. The [Apple Metal renderer](studio/) exports replays at 3840 × 2160 and 60 fps.

## Architecture Design

Run Lenat and your simulator locally or on a [cloud VM](docs/feedback.md#headless-linux). Between trials, a CLI, [agent SDK](docs/feedback.md#agent-sdks) or [model API](#choose-a-model) uses simulation feedback to propose a policy edit. The policy stays fixed during each trial.

![Lenat runs the policy, sends development feedback to a model and validates the proposed code. It keeps the better policy for the next round and freezes it before an independent audit.](docs/architecture.svg)

The [automated loop](docs/feedback.md#selection-and-evidence) accepts an edit only if it improves results on both development and fresh confirmation cases while preserving every previous pass. The model never sees the final audit.

For the seven demos, I guided the edits in chat.

Built entirely with **GPT-6.3 Astra (Extra High)** in Codex.<br>
Inspired by Jiayi Weng’s blog post [*Beating Neural Nets with Code*][weng].

## Quick Start

```sh
git clone https://github.com/CoreSheep/lenat.git
cd lenat
```

[**Custom simulators**](docs/feedback.md#bring-your-own-simulator) · [**Models and agents**](#choose-a-model) · [**Python isolation**](docs/feedback.md#complete-python-policies) · [**Headless Linux**](docs/feedback.md#headless-linux) · [MIT License](LICENSE)

[Try the offline example](docs/feedback.md#try-it-offline) with Python 3.12 or follow the setup below to run the built-in simulations.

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
.venv/bin/python -m lenat list
.venv/bin/python -m lenat eval penspin --seeds 40100,40101
```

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
.venv/bin/python -m lenat optimize penspin --agent kimi --model kimi-k3.1-pro --rounds 2 --max-tokens 8192
```

Lenat saves the selected policy, decisions and independent audit in `output/lenat/`.

[OpenAI setup](docs/feedback.md#openai-on-macos) · [Kimi, MiniMax and Gemini examples](docs/feedback.md#kimi-minimax-and-gemini) · [Use Codex, Claude Code, Hermes or Antigravity](docs/feedback.md#models-and-agents)

### Agent SDKs

Install both [agent SDKs](docs/feedback.md#agent-sdks) on the machine running Lenat. Set your provider’s API key and choose one of the two paid examples.

```sh
uv pip install --python .venv/bin/python -e '.[openai-sdk,claude-sdk]'

# OpenAI Agents SDK
.venv/bin/python -m lenat optimize examples.catch:task --agent openai-sdk --model gpt-5.4-mini --rounds 2

# Claude Agent SDK
.venv/bin/python -m lenat optimize examples.catch:task --agent claude-sdk --model claude-sonnet-4-6 --rounds 2
```

Both SDKs [retry transient failures](docs/feedback.md#sdk-retries) up to twice per proposal. Set `--retries 0` to disable retries.

## Limitations and Future Work

1. **Generalization to Real Robots**<br>
   We've tested a narrow range of disturbances. Both failed spins began with the pen almost 4 mm off center. Real robots also face changes in friction, lighting, and camera position. I want to keep testing and refining the code under those conditions. My bet is that fast iteration with a strong LLM could give code-based policies an edge over neural policies.

2. **Measuring Online Learning Efficiency**<br>
   Now that the agent can test its own edits, I want to measure how many trials and how much time it takes to improve a policy. I think the speed and efficiency of that loop will determine how far heuristic AGI can go. I'm optimistic.

3. **Outlook for Coding Agents**<br>
   **The era of coding agents as policy optimizers is here.**

## References

- Jiayi Weng · [*Beating Neural Nets with Code*][weng]
- Google DeepMind · [MuJoCo][mujoco]
- Junhan Sun · [Five JEPA tasks on X][junhan]

<a id="citation"></a>

## Citing Lenat

Li, J. (2026). *Lenat: A general framework for heuristic learning* (Version 0.1.0) [Computer software]. GitHub. [https://github.com/CoreSheep/lenat](https://github.com/CoreSheep/lenat)

[BibTeX](docs/citation.bib) · [CSL-JSON](docs/citation.json) · [CITATION.cff](CITATION.cff)

```bibtex
@software{li2026lenat,
  author    = {Li, Jiufeng},
  title     = {{Lenat: A General Framework for Heuristic Learning}},
  year      = {2026},
  version   = {0.1.0},
  publisher = {GitHub},
  url       = {https://github.com/CoreSheep/lenat}
}
```

[eurisko]: https://www.sciencedirect.com/science/article/abs/pii/S0004370283800058
[junhan]: https://x.com/DavidSunok47/status/2135715950850867289?s=20
[weng]: https://trinkle23897.github.io/beating-neural-nets/#en
[mujoco]: https://github.com/google-deepmind/mujoco
[videos]: https://github.com/CoreSheep/lenat/releases/tag/m4-demos-v1
[reel]: https://github.com/CoreSheep/lenat/releases/download/m4-demos-v1/all-seven.mp4
[01]: https://github.com/CoreSheep/lenat/releases/download/m4-demos-v1/01-spell-jepa.mp4
[02]: https://github.com/CoreSheep/lenat/releases/download/m4-demos-v1/02-restore-j.mp4
[03]: https://github.com/CoreSheep/lenat/releases/download/m4-demos-v1/03-turn-cube.mp4
[04]: https://github.com/CoreSheep/lenat/releases/download/m4-demos-v1/04-pens-in-cup.mp4
[05]: https://github.com/CoreSheep/lenat/releases/download/m4-demos-v1/05-dock-earbud.mp4
[06]: https://github.com/CoreSheep/lenat/releases/download/m4-demos-v1/06-pen-spin.mp4
[07]: https://github.com/CoreSheep/lenat/releases/download/m4-demos-v1/07-atari.mp4

---

Named after Douglas B. Lenat, whose pioneering work on [EURISKO][eurisko] explored how machines could discover and improve their own heuristics.
