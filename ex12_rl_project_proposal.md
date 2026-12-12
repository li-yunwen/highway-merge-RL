# Deep RL project proposal: learning to merge with memory

## Recommendation

**This is my first choice for a one-month deep RL course project.** It combines an interesting decision-making problem, reusable control code, clear evaluation metrics, and connections to recent work on partial observability, adaptation, and hybrid planning.

Proposed title: **Learning to Merge with Memory under Uncertain Driver Behavior**.

Main research question:

> Does remembering how nearby vehicles respond help an RL policy merge safely and efficiently with unfamiliar simulated driver styles?

This proposal expands the assessment discussed in the terminal. It is based on inspection of the local code and a literature search. Simulator throughput, dependency compatibility, and training performance have not been benchmarked, so the one-month schedule is a scope estimate.

## What is already available

The existing project is in `student-group-pdm4ar-2024hs-ex12-tailgaters-master`.

Useful entry points:

- [Exercise description](student-group-pdm4ar-2024hs-ex12-tailgaters-master/docs/12-highway_driving.md)
- [Your existing agent](student-group-pdm4ar-2024hs-ex12-tailgaters-master/src/pdm4ar/exercises/ex12/agent.py)
- [Scenario construction](student-group-pdm4ar-2024hs-ex12-tailgaters-master/src/pdm4ar/exercises_def/ex12/sim_context.py)
- [Evaluation pipeline](student-group-pdm4ar-2024hs-ex12-tailgaters-master/src/pdm4ar/exercises_def/ex12/ex12.py)
- [Performance metrics](student-group-pdm4ar-2024hs-ex12-tailgaters-master/src/pdm4ar/exercises_def/ex12/perf_metrics.py)

The task is to reach a desired highway lane among reactive traffic. The supplied cases cover simple lane changes, dense traffic, and a challenging merge that depends on another vehicle yielding.

Your agent already makes gap-acceptance and desired-speed decisions, then uses PID-style control to generate acceleration and steering-rate commands. It contains separate decision branches for simpler and denser situations. This provides a useful classical baseline and reusable low-level control.

The simulator uses a kinematic bicycle vehicle model. In the scenario builder, integration runs at 0.05 seconds and commands update at 0.1 seconds. Ego observations use a 40-meter visibility sensor with occlusion; visible vehicle states are noiseless. Thus, the observations contain structured state information rather than raw LiDAR point clouds.

## Why this is a meaningful RL problem

The agent must balance immediate safety against creating or accepting a future merging opportunity. Other vehicles react to the ego vehicle, and some relevant vehicles may be hidden by occlusion.

Two situations can look similar in one observation but have different histories: in one, a rear vehicle has slowed to accommodate the ego; in another, it has maintained speed. A policy with memory can potentially distinguish them.

The project should test that hypothesis. A positive result could be fewer collisions at comparable merge times, or faster merging at comparable collision rates. A careful explanation of when memory fails would also be a useful result.

## Proposed approach

### Learn behavior decisions and reuse low-level control

Refactor the existing controller so a neural policy chooses maneuver and speed targets, and the controller tracks those targets. This is a smaller learning problem than directly learning acceleration and steering-rate control together.

A possible initial action set is:

- Hold the current lane and maintain a speed target.
- Hold the current lane and slow down to seek a gap.
- Hold the current lane and accelerate within the permitted range.
- Initiate a merge toward the goal lane with a chosen speed target.

Keep the first action space small. Specify how a maneuver persists between decisions and when a merge is considered committed or complete. Reset controller integrators consistently when targets change. These details should be shared across learned methods.

The behavior policy can update more slowly than the 10 Hz low-level controller, with the chosen target held between policy decisions. Fix this rate across comparisons.

### Observation

Use a compact vector with:

- Ego speed, heading error, steering state, and lateral displacement from the current and goal lane.
- Relative longitudinal and lateral positions and relative velocities of a fixed number of nearby vehicles.
- Visibility or presence masks for unused and occluded vehicle slots.
- Previous maneuver and speed target, plus controller state where needed to avoid hiding important control dynamics.

Express positions relative to the ego and road direction. Avoid dependence on absolute map coordinates or scenario names. Define consistent vehicle-slot ordering or tracking so changes in ordering do not create artificial motion.

### Algorithms

1. **Classical baseline:** your existing heuristic controller.
2. **RL baseline:** feedforward PPO trained on varied traffic.
3. **Main method:** recurrent PPO with an LSTM or GRU, trained on the same traffic distribution.

Use an existing PPO implementation after checking compatibility with the environment. Keep network size and tuning effort reasonably comparable. Recurrent PPO is established; the contribution is the controlled investigation of memory and generalization in this setting.

If time permits, a short observation-stack baseline can help distinguish the benefit of recent history from the benefit of a recurrent architecture specifically.

## A necessary simulator change: driver diversity

The current scenario builder constructs every background vehicle using a default `IDMAgent()`. Heterogeneous driver behavior is therefore something to add deliberately.

After inspecting the installed IDM implementation and parameter interface, vary supported quantities such as desired speed, following time headway, acceleration, and braking parameters. Do not assume that a reaction-delay parameter exists without checking the implementation.

Also vary initial spacing, relative speeds, and traffic density, while rejecting invalid starting configurations. A different random seed alone does not establish that the current fixed scenarios produce meaningful diversity.

Train on a defined parameter distribution and reserve unseen combinations and, where practical, separate scenario layouts for evaluation. Describe the result as generalization across **simulated driver styles**; success with IDM traffic does not establish generalization to human drivers.

## Reward and evaluation

Use a simple reward combining successful merging, a collision penalty, a time cost, and small penalties for uncomfortable or unnecessarily disruptive behavior. Include timeout failures so waiting forever is not an attractive strategy. Define successful merging using lane position and heading, with a short stability requirement if appropriate.

Reward weights are training choices. Report the underlying task metrics separately:

| Metric | Purpose |
| --- | --- |
| Collision rate | Safety |
| Successful merge rate | Task completion |
| Time to successful merge | Efficiency |
| Minimum time to collision | Near-miss risk |
| Ego acceleration or jerk | Comfort |
| Braking imposed on nearby vehicles | Disruption to traffic |
| Policy and controller computation time | Runtime cost |

The existing metrics already cover several of these. Braking imposed on other vehicles may need a separate calculation.

Evaluate all methods on the same held-out episodes. Use multiple training seeds, preferably at least three if runtime permits, and report variation. Report merge time alongside failures so a method cannot look fast merely because it succeeds only on easy cases.

The minimum experiment compares the three methods above. A useful additional ablation removes driver randomization while retaining memory. Keep observations, low-level control, training budgets, and evaluation conditions aligned so the comparison isolates the intended change.

## Recent research connections

### RL combined with analytical planning

[Langmann et al., *Reinforcement Learning-based Dynamic Adaptation for Sampling-Based Motion Planning in Agile Autonomous Driving* (2025 preprint)](https://arxiv.org/abs/2510.10567) uses RL as a high-level behavioral selector that changes an analytical planner's cost parameters.

The connection is the division between learned behavior and conventional planning or control. Your project would apply that principle to merging with limited observations; it would not reproduce the paper's racing task or full method.

### Learning with privileged information under partial observability

[Li et al., *Guided Policy Optimization under Partial Observability* (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/398753ddd2e10ce39d0c620e85fab922-Abstract-Conference.html) co-trains a privileged guider and a learner with restricted observations.

This provides a current research connection and a possible extension: allow a training-only teacher to observe hidden vehicles or driver parameters, while the deployed policy relies on its observation history. The core project can remain feedforward versus recurrent PPO.

[Messikommer et al., *Student-Informed Teacher Training* (ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a8223b0ad64007423ffb308b0dd92298-Abstract-Conference.html) also highlights why a privileged teacher can be difficult for a partially informed student to imitate. This is useful background if pursuing the teacher extension.

## Engineering work and scope control

The existing evaluation pipeline runs whole episodes and generates animations and reports. Training needs a lightweight environment with `reset()` and `step()`, rendering disabled, explicit termination conditions, and clean controller resets. Inspect the simulator's stepping API before committing to a wrapper design.

The first few days should establish environment correctness and measured steps per second. Estimate the time for training several seeds from that measurement. Simulator throughput may matter more than neural-network size; hardware requirements are not yet measured.

Keep the core scope to one merge task family, a small behavior action space, compact state observations, and one memory-based extension. Add privileged-teacher learning only after the main experiments work.

## One-month plan

| Week | Deliverable |
| --- | --- |
| 1 | Restore dependencies; reproduce the classical baseline; build and verify a fast environment; introduce valid traffic variation; measure throughput |
| 2 | Train feedforward PPO; settle observations, actions, termination, and reward; verify held-out evaluation |
| 3 | Train recurrent PPO under the same conditions; run the main comparison and one focused ablation |
| 4 | Freeze methods; evaluate held-out episodes and multiple seeds; analyze failures; prepare plots, videos, and the report |

An early checkpoint is essential: by the end of week 1, the environment should reset reliably, produce varied valid episodes, and support an initial learning run. Simplify the scenario family or action space if that is not achieved.

## Expected deliverable and comparison with ex11

A strong final presentation would contain a clear hypothesis, the three-method comparison, a generalization experiment, representative videos, and analysis of situations where memory helps or fails. A new RL algorithm is not required.

Compared with ex11, this choice offers a more direct study of interactive decision-making and partial observability. Its main risks are traffic generation, simulator integration, and overclaiming adaptation from a narrow set of drivers.

For a project centered on dynamics uncertainty and optimization, see [the ex11 proposal](ex11_rl_project_proposal.md).

---

## Follow-up research assessment: course-project feasibility

**Yes—highway merging can be a strong one-month RL course project.** There is substantial research behind it, including algorithms considerably more sophisticated than DQN. My failed prototype demonstrated weaknesses in that training setup; it did not establish that the problem is unsuitable.

My assessment of your three requirements:

| Requirement | Assessment |
|---|---|
| Visually promising results | **Good potential:** waiting for a gap, adjusting speed, responding to yielding drivers, and completing a dense merge are clearly visible behaviors. |
| Finishable in one month | **Reasonable with a focused experiment and existing implementations.** Building a simulator, a new RL algorithm, and photorealistic driving together would be too much. |
| Supports frontier algorithms | **Yes.** Safe/constrained RL, latent-state inference, world-model RL, diffusion policies, and privileged teacher/student learning all have relevant connections. |

There is a distinction between “an advanced course project” and “a new state-of-the-art driving system.” The former is realistic here.

### What researchers have actually done

These are particularly relevant examples from the papers and implementations I checked:

| Work | What they do | Relevance to your project |
|---|---|---|
| **Latent-state inference for on-ramp merging, 2024** | Combines PPO for longitudinal control, DQN for lane changes, a learned driver-style predictor, and a safety controller. | Direct evidence that merging can support research on hidden driver intentions and partial observability. [Paper, original version](https://arxiv.org/html/2403.11852v1) |
| **Human-aligned Safe RL for Highway On-Ramp Merging, 2025** | Uses constrained RL—Lagrangian discrete SAC—with MPC control and action shielding. Separates safety costs from task reward. | **The most practical starting point I found.** The authors provide training code for ordinary SAC, constrained SAC, PPO, and shielding variants. [Paper](https://arxiv.org/abs/2503.02624), [official code](https://github.com/wenqing-2021/On_Ramp_Merge_Safe_RL) |
| **AM-DIMPO, 2026** | Uses a diffusion policy with accelerated sampling and action masking for dense on-ramp merging. | Directly answers your “has someone used fancy algorithms?” question. However, code is available upon request rather than through a public release, increasing reproduction risk. [Paper](https://www.mdpi.com/2076-3417/16/8/3687) |
| **Think2Drive, ECCV 2024** | Learns a latent world model and trains a driving planner through imagined rollouts in CARLA. | Strong evidence for model-based RL in broader autonomous driving. The reported training uses a single A6000 for three days; that is not a runtime estimate for your 3070. [Conference paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6129_ECCV_2024_paper.php) |
| **Guided Policy Optimization, ICLR 2026** | Co-trains a privileged-information guider and a partially observed learner, keeping their policies aligned. | A genuinely recent algorithmic direction. Applying it to merging would be **our adaptation**; the paper evaluates other control and memory tasks. [Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/398753ddd2e10ce39d0c620e85fab922-Abstract-Conference.html) |

Industry research also takes RL seriously. Apple’s **“Robust Autonomy Emerges from Self-Play,” ICML 2025**, trains driving policies through large-scale multi-agent self-play. Its reported training covers 1.6 billion simulated kilometres, using an eight-GPU node. This supports the scientific relevance of interactive driving, but its scale is far beyond the appropriate target for this project. It is research evidence, not evidence that such a policy is deployed in production vehicles. [Apple research page](https://machinelearning.apple.com/research/robust-autonomy-emerges)

### What I would recommend for you

I would choose:

> **Risk-Aware Interactive Highway Merging with Constrained Reinforcement Learning**

The research question would be:

> Can explicit safety constraints improve merging under unfamiliar traffic conditions, while preserving reasonable merge time?

This gives you an achievable core:

- **Baseline:** a sensible gap-acceptance controller, potentially using your preserved PID implementation for comparison.
- **Ordinary RL:** SAC.
- **Main method:** constrained SAC with a learned safety-cost critic and Lagrange multiplier.
- **One extension:** action shielding **or** memory—not every extension together.

Keep the observation encoder and low-level controller identical across learned methods. Include relevant vehicles in both the current and target lanes. The policy must be able to reconsider its maneuver.

Crucially, if shielding produces the safe behavior, we must measure that contribution: compare against a heuristic with the same shield and report intervention frequency. Otherwise we could again attribute a controller’s work to RL.

The public merging implementation above substantially reduces the engineering uncertainty. I would first reproduce its behavior, then add a controlled extension or transfer test using your original scenes. Public code is a starting point; I have not run that repository yet.

### Where the “frontier” component fits

PPO, SAC, recurrence, and attention are established techniques. Adding a Transformer does not automatically make the project frontier research.

For a genuinely recent extension, **GPO under partial observability** is well motivated:

- During training, the guider can access hidden vehicles and simulated driver parameters.
- The deployed learner receives limited observations and history.
- Test whether privileged guidance helps it learn useful interaction behavior.

That is a stronger research story than “try several neural architectures.” However, it is a higher-risk one-month route because implementation and adaptation still need verification. I would choose **either constrained RL as the core or GPO as the core**, rather than combining them immediately.

Diffusion policies and full world-model driving are also relevant, but I would give them lower priority under your deadline.

### What would make the final presentation convincing

Aim for paired demonstrations with identical initial conditions:

1. A fast rear vehicle approaches: the policy waits, then merges behind it.
2. A cooperative driver yields: the policy recognizes the opportunity and merges.
3. A driver does not yield: the policy delays or changes its speed.
4. Traffic becomes denser: show both successful behavior and the remaining failures.

Overlay trajectories, selected actions, clearance, and predicted risk. A clear 2D demonstration of these behaviors is more convincing than attractive 3D footage of an agent taking an easy gap.

My one-month scope estimate would be:

| Week | Deliverable |
|---|---|
| 1 | Reproduce an existing implementation; validate dynamics, observations, blocked gaps, and useful waiting behavior. |
| 2 | Train ordinary and constrained RL on the same varied traffic distribution. |
| 3 | Implement one extension and run ablations plus multiple training seeds. |
| 4 | Freeze policies, evaluate held-out conditions, produce videos and the report. |

**I would keep this topic**, with a firm first-week checkpoint: the baseline must demonstrate meaningful gap-dependent decisions and beat “always merge” on deliberately blocked cases. That would give you a credible course project, a visually understandable result, and a defensible connection to current research—without depending on reproducing an industrial-scale system.
