# Highway Merging and Goal-Conditioned Driving

**Yunwen Li** · Deep Reinforcement Learning · Tsinghua University · Fall 2026

[Final report (PDF)](report/05_final_report/final_report.pdf) · [Presentation (PPTX)](report/04_final_ppt/From%20Rule-Based%20Merging%20to%20Goal-Conditioned%20Driving.pptx)

## Driving tasks

We first trained three policies to merge from an entrance ramp into the right lane. We then extended the task to four starting lanes and trained a single policy to reach either highway lane at a specified distance.

<p align="center">
  <img src=".github/Fig1_tasks.png" width="550" alt="Single-ramp merging and goal-conditioned driving with four starting lanes and two target lanes.">
</p>

## Method

We compared three advantage actor–critic (A2C) policies. **Slot** selects a gap, **Hybrid** controls acceleration and merge timing, and **End-to-End** controls acceleration and steering rate.

<p align="center">
  <img src="report/05_final_report/assets/Fig2_control.svg" width="44%" alt="Control decisions made by each policy and its conventional controllers.">&emsp;<img src="report/05_final_report/assets/Fig3_network.svg" width="49%" alt="Separate actor and critic networks, each with two 128-unit hidden layers.">
</p>

We extended the End-to-End policy to goal-conditioned driving by providing the lateral offset to the target lane and the remaining distance to the goal line. To evaluate whether the policy followed different goals, we tested each initial state twice, once for each target lane.

The policy initially trained in dense traffic often stopped on empty roads. We therefore trained a second policy across three traffic conditions (empty, sparse, and dense) to improve generalization.

## Results

- All three policies averaged over **98%** success on held-out roads. Hybrid and End-to-End merged in about **3.2 s**, compared with **6.2 s** for Slot.
- With equal training budgets, mixing traffic densities raised empty-road success from **15.23% to 100%**.
- From **94.24%** of 12,000 test starts, the same policy reached both target lanes in separate trials.

<p align="center">
  <img src=".github/goal_paired_1925.png" width="100%" alt="Starting from the same traffic scene, the policy stays in the left lane or changes to the right lane. Both trials reach the goal line after 8.5 seconds.">
</p>

## Experiment outputs

[Download the outputs folder](https://cloud.tsinghua.edu.cn/f/25428f1ec2a04bcc8d19/?dl=1)

The folder contains trained checkpoints, training logs, evaluation results, and diagnostics. Place `outputs/` next to `highway_rl/` at the repository root to run the [evaluation commands](report/05_final_report/README.md#goal-conditioned-driving).
