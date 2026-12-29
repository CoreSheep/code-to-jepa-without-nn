# Heuristic Learning for Robotics and Atari

[**84-second reel**][reel] · [4K downloads][videos] · [1,000 trials](validation/holdout.jsonl) · [Reproduce](REPRODUCE.md)

Seven simulated tasks run locally on **16.47 KiB of policy code**. The controllers use no neural networks or gradient descent.

Built entirely with **GPT-6.3 Astra (Extra High)** in Codex.<br>
Inspired by Jiayi Weng’s blog post [*Beating Neural Nets with Code*][weng].

[![Robot arms spelling JEPA, a five-finger pen spin and an Atari brick clear](docs/preview.webp)][videos]

| # | Task | [Code](validation/policy-sizes.json) | Standard | Shifted | Demo |
|---|---|---:|---:|---:|---|
| 01 | Spell JEPA | 1.75 KiB | 100/100 | 20/20 | [MP4][01] |
| 02 | Restore J after four disturbances | 3.68 KiB | 100/100 | 20/20 | [MP4][02] |
| 03 | Turn a cube layer 90° | 1.62 KiB | 100/100 | 20/20 | [MP4][03] |
| 04 | Put two pens in a cup | 1.46 KiB | 100/100 | 20/20 | [MP4][04] |
| 05 | Dock an earbud and close the case | 1.22 KiB | 100/100 | 20/20 | [MP4][05] |
| 06 | Spin a pen 360° and catch it | 5.15 KiB | 100/100 | 98/100 | [MP4][06] |
| 07 | Clear all 108 Atari bricks | 5.18 KiB | 98/100 | 100/100 | [MP4][07] |

We froze the policies and [committed 1,000 fresh seeds](validation/plan.json) before testing. Results show passes / trials. [Shifted starts](REPRODUCE.md#fresh-test) move objects farther or vary the paddle position. The demos use a separate seed.

## What changed

- **Atari** — Choosing where the ball hits the paddle raised clears from [75 to 99](validation/aim-comparison.json) on the 100 seeds behind the video’s 99% label. The median frame count fell 37% in the 74 games both versions cleared.
- **Pen spin** — Coordinating the thumb lift and catch raised success from [78 to 98](validation/results.json) on 100 paired starts within ±4 mm.
- **Feedback time** — A headless rerun on an M4 Pro took [0.40 s for the pen, 1.59 s for Atari and 12.20 s for all seven](validation/timing.json). These medians exclude editing and rendering.

On [two separate MuJoCo tasks](REPRODUCE.md#neural-comparison), our controllers matched the published neural baseline on one and trailed on the other. We did not benchmark online learning speed.

## Run on Apple Silicon

Requires Xcode Command Line Tools, `uv` and FFmpeg.

```sh
python3 verify.py                  # Check the recorded results offline
./setup.sh
./run.sh all --reactive
./run.sh penspin --studio          # Open an interactive replay
./run.sh all --reactive --video    # Export 4K at 60 fps
```

## References

- Junhan — [Five JEPA tasks on X][junhan]
- Jiayi Weng — [*Beating Neural Nets with Code*][weng]

[junhan]: https://x.com/DavidSunok47/status/2135715950850867289?s=20
[weng]: https://trinkle23897.github.io/beating-neural-nets/#en
[videos]: https://github.com/CoreSheep/code-to-jepa-without-nn/releases/tag/m4-demos-v1
[reel]: https://github.com/CoreSheep/code-to-jepa-without-nn/releases/download/m4-demos-v1/all-seven.mp4
[01]: https://github.com/CoreSheep/code-to-jepa-without-nn/releases/download/m4-demos-v1/01-spell-jepa.mp4
[02]: https://github.com/CoreSheep/code-to-jepa-without-nn/releases/download/m4-demos-v1/02-restore-j.mp4
[03]: https://github.com/CoreSheep/code-to-jepa-without-nn/releases/download/m4-demos-v1/03-turn-cube.mp4
[04]: https://github.com/CoreSheep/code-to-jepa-without-nn/releases/download/m4-demos-v1/04-pens-in-cup.mp4
[05]: https://github.com/CoreSheep/code-to-jepa-without-nn/releases/download/m4-demos-v1/05-dock-earbud.mp4
[06]: https://github.com/CoreSheep/code-to-jepa-without-nn/releases/download/m4-demos-v1/06-pen-spin.mp4
[07]: https://github.com/CoreSheep/code-to-jepa-without-nn/releases/download/m4-demos-v1/07-atari.mp4
