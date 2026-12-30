# Future development

**Design proposal · December 2026** · [Current workflow](feedback.md#selection-and-evidence) · [Experiment protocol](../REPRODUCE.md)

Trinkle should let someone replace a game, a robot or a scheduling problem without rewriting how policies are compared. Start with one question. **Can an independently checked program do better on unseen cases within a fixed budget?**

**Experimental.** [Team memory and recursive self-improvement](memory-and-self-improvement.md) support private recall, paired strategy trials and reviewed presets. The [first comparison](../validation/memory-results.md) found no reliable speed or accuracy gain. Next, measure how often a strategy can change on longer tasks before expanding the search space.

## In the integration branch

[Process batches](batch.md) support [selection and final tests](parallel-selection.md). A [local ledger](resume.md) keeps the original draw across interruptions. [CartPole](gymnasium.md), [Tic Tac Toe](pettingzoo.md) and [bridge placement](level-design.md) exercise control, turn-based play and procedural design through the same task interface.

[Three offline games](game-evaluation.md) exercise rule selection on disjoint cases across revisions. Next, vary board geometry, piece distributions and launch speeds, then measure how often a fixed policy transfers. Hold out entire rule variants as well as seeds.

On an M4 Pro, eight local processes evaluated 32 pen spins in 0.80 seconds versus 4.28 seconds serially. Using eight workers increased the time for 32 inexpensive catch trials from 0.071 to 0.146 seconds. Keep the default serial and let users choose based on [measured workloads](batch.md#worker-scaling-on-apple-m4-pro).

## What stays small

[Task](../src/trinkle/eval.py) already owns a case from setup through scoring. Keep this as the extension point. A robot can call the policy at every step. A level generator can call it once per placement. A scheduler can return an entire schedule for an independent feasibility check. Only the task needs to know which kind of case it runs.

Keep the standard library sufficient for the core. A coding agent proposes code between trials. A frozen policy receives declared observations and returns bounded actions. Keep simulator state, case IDs, reward computation, credentials and held-out examples out of its inputs. Keep generated Python in a disposable sandbox per episode.

## Target architecture

```mermaid
flowchart TB
  A["Agent · code proposals"] --> B["Selection · budget and paired comparisons"]
  B --> C["Ordered evaluation · serial or worker pool"]
  C --> D["Trusted task · reset, run and score"]
  D <-->|observations and actions| E["Fixed policy"]
  D --> F["Trial record · outcome, cost and provenance"]
  F --> B
  B -->|allowed training feedback only| A
  B -->|freeze selected code| G["Independent test · reserved case IDs"]
  G --> H["Same evaluator and task"]
  H --> I["Test report · no path back to the agent"]
```

The [current loop](../src/trinkle/loop.py) already separates training, fresh confirmation, validation and a final test. Local processes share the same evaluation interface. Recovery covers frozen tests. Capturing simulator provenance automatically, restarting optimization and coordinating multiple machines remain open work.

## Implementation order

P0 is in review. P1 covers additional provenance and replay checks beyond local test recovery.

| Priority | Deliverable | Acceptance test |
|---|---|---|
| P0 | Ordered local batches for independent cases | With 1, 2 and 4 workers, compare every trial and its order, including failures. Measure wall time and memory. Keep serial execution available for small jobs. |
| P0 | A reusable single-agent Gymnasium adapter and one procedural design example | Run a real control episode and a playable level through the same evaluation module. Check reset, terminal events, caps, cleanup and invalid actions. No optimizer edits for a new task. |
| P1 | Versioned run records and recovery | Interrupt after reserving a test, restart and complete only missing cases. The final ordered log must equal an uninterrupted run. Reject a changed scorer, simulator, policy, grouping function or split. |
| P1 | Share the batch implementation across evaluation, selection and replay | Match serial promotion decisions on fixed proposals. Reproduce the [1,000 archived trials](../validation/holdout.jsonl) byte for byte. Preserve invalid-action accounting during final testing. |
| P2 | Multi-agent play and a second robotics engine | Demonstrate a turn-based match with hidden information and a mobile robot using sensors. Swap player roles and vary the robot world without changing selection logic. |
| P3 | Remote workers, if the measurements justify them | Compare a fixed workload on one machine and two. Preserve case IDs through a lost worker. Report elapsed time and total cost, including transfer and startup. |

### Execution and recovery

- **Parallelize independent cases first.** [The holdout runner](../validation/holdout.py) already uses processes. [Evaluation](../src/trinkle/eval.py) runs cases in order. Resolve a trusted task by name inside each worker so closures and simulator handles stay local. Keep frames in the worker and return compact outcomes. Bound concurrency and queue depth. Group short episodes to amortize startup.
- **Keep promotion decisions ordered.** Compare candidate and incumbent on identical cases. Complete the entire paired batch before accepting an edit. A slow failure counts. Retry infrastructure failures against the same case ID with a limit. Record an invalid action as a policy failure. An incomplete batch cannot promote a policy.
- **Make results resumable.** Record the policy digest, task and scorer revisions, simulator and asset versions, scenario generator, grouping rule, dependency lock, hardware class and budget. Give each trial a stable key using run, stage, policy and case ID. Start with a single local writer and a unique key per result. Reject conflicting duplicates. A distributed queue can use the same keys later.
- **Protect the test.** Reserve a single draw before evaluation and preserve it across retries. A test worker only needs the selected pair and assigned cases. Model credentials stay with the proposer. Keep raw prompts and traces private. Record reviewed metrics, hashes and failure codes in public results.

### Generalization and cost

Split by the unit that can leak. Two seeds can share a map, object layout, opponent or trajectory. Use the existing `case_group` hook for exact repeats. For whole families, preassign families to partitions and sample many variations inside each family. That requires an explicit case manifest beyond today's one-case-per-group option.

| Domain | Train and confirm | Hold out | Independent check |
|---|---|---|---|
| Robotics | Vary starts and contact conditions | Unseen shapes, friction ranges, camera poses and disturbance schedules | Task success, safety limits, worst-group failure rate |
| Gameplay | Vary starts and opponent behavior | Opponent families and player roles | Legal actions and paired win rates after swapping seats |
| Level design | Adjust obstacle and route rules | Layout families and solver types | Reachability, difficulty range and diversity against a fixed baseline |
| Scheduling | Adjust dispatch and tie-breaking rules | Workload families and load spikes | Independent constraint checker, completion time and tail latency |

Lock the trial budget and target before comparing agents. Track successes by family, paired gains and losses, trial count to target, wall time, model calls, tokens, cost and peak memory. Report missed targets too. Count unique families alongside seeds. For correlated cases, estimate uncertainty by resampling families. Keep the final test outside budget tuning.

For local scaling, use the same policy and ordered cases at 1, 2, 4 and 8 workers. Include process startup. Record warm throughput separately. Compare a cheap task, a contact simulation and a long game. Report median time, p95 case latency and peak memory over repeated runs. A speedup for simulation alone says little about an optimization round dominated by a model call.

## Simulator roadmap

Existing tasks include MuJoCo, Gymnasium control tasks and Atari via the [Arcade Learning Environment](https://ale.farama.org/). A custom [Python task](../examples/catch.py) already works without any simulator package. The options below are candidates for additional coverage.

| Order | Candidate | What it would test |
|---|---|---|
| First | [Gymnasium](https://gymnasium.farama.org/api/env/) with CartPole, then [Box2D LunarLander](https://gymnasium.farama.org/environments/box2d/lunar_lander/) | Reuse reset and step handling. Distinguish termination from truncation. Benchmark [vector environments](https://gymnasium.farama.org/api/vector/) before adding another scheduler. |
| Next | [MiniGrid DoorKey](https://minigrid.farama.org/environments/minigrid/DoorKeyEnv/) | Partial observations and per-episode memory. Prove state resets between trials. |
| In review | [PettingZoo AEC](https://pettingzoo.farama.org/main/api/aec/) and [Parallel](https://pettingzoo.farama.org/api/parallel/) | The current adapter covers turn order with fixed opponents. Simultaneous actions need a separate adapter. Keep each player's legal actions and private observations separate. |
| Next | [Webots](https://github.com/cyberbotics/webots) | Test a second robotics engine on a sensor-driven navigation problem. Check headless startup, reset determinism and real performance on Apple Silicon before claiming support. |
| As needed | [OpenSpiel](https://openspiel.readthedocs.io/en/latest/concepts.html) and [dm_control](https://github.com/google-deepmind/dm_control) | Add chance nodes and information states for games, or more control tasks on the existing MuJoCo engine. |
| After profiling | [ManiSkill](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html), [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html) and [MuJoCo Warp](https://mujoco.readthedocs.io/en/stable/mjwarp/index.html) | Evaluate parallel robotics workloads on separate, appropriately provisioned machines. Keep GPU packages optional. Verify physics and task outcomes against the CPU reference. |

Add one adapter with a real workload at a time. Preserve the existing [robot replay path](../src/trinkle/tasks/_base.py) until a replacement matches the frozen evidence. Introduce structured observations, action masks or bounded arrays when a second task needs them. Keep parsing, scoring and environment cleanup in the adapter.

## Beyond simulation

**World models.** Start with a code-defined transition rule for a simple dynamical system. Let the agent edit the rule. Evaluate one-step error and long-horizon drift against independent trajectories, then score the resulting plan in the original environment. Split whole trajectories before making windows. A policy evaluated only by its own model can exploit model errors.

**Diffusion workflows.** A separate experiment could search over a numerical integration schedule or stopping rule on a fixed, analytic denoising problem. Compare error at equal function-evaluation budgets. A learned denoiser introduces neural inference and must be reported separately from the neural-free demos. Keep learned backends outside the default runtime.

**When to stop.** A task needs a bounded candidate, repeatable inputs and a trustworthy independent score. Where quality depends on human judgment, collect blinded reviews or leave the decision with a human. Defer cluster infrastructure, automatic deployment and a universal plugin registry until measured workloads demand them.
