"""Train a small DQN and evaluate a validation-selected checkpoint."""

import argparse
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".uv-cache/matplotlib"))

import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from highway_rl.env import MergeEnv


def rollout(model, seed, *, original=False, mode="learned", record=False, two_ahead_probability=0.35):
    env = MergeEnv(two_ahead_probability=two_ahead_probability)
    obs, info = env.reset(seed=seed, options={"original": original})
    rng = np.random.default_rng(seed)
    frames = [env.snapshot()] if record else []
    total_reward = 0.0
    while True:
        if mode == "random":
            action = int(rng.integers(6))
        elif mode == "immediate_merge":
            action = 4
        else:
            action = int(model.predict(obs, deterministic=True)[0])
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if record:
            frames.append(env.snapshot())
        if terminated or truncated:
            break
    env.close()
    return {"seed": seed, "original": original, **info, "return": total_reward, "frames": frames}


def summarize(results):
    outcomes = Counter(r["outcome"] for r in results)
    successes = [r for r in results if r["outcome"] == "success"]
    return {"episodes": len(results), "success_rate": outcomes["success"] / len(results),
            "collision_rate": outcomes["collision"] / len(results),
            "offroad_rate": outcomes["offroad"] / len(results),
            "timeout_rate": outcomes["timeout"] / len(results),
            "mean_success_time": float(np.mean([r["time"] for r in successes])) if successes else None,
            "mean_return": float(np.mean([r["return"] for r in results]))}


class Validate(BaseCallback):
    def __init__(self, output, interval, probability=0.35):
        super().__init__()
        self.output = output
        self.interval = interval
        self.probability = probability
        self.require_original = probability > 0
        self.best_score = (-1, -1, -float("inf"))
        self.rows = []
        self.started = time.perf_counter()

    def _on_step(self):
        if self.num_timesteps % self.interval:
            return True
        results = [rollout(self.model, seed, two_ahead_probability=self.probability) for seed in range(1000, 1030)]
        stats = summarize(results)
        original = rollout(self.model, 0, original=True)
        row = {"steps": self.num_timesteps, "elapsed_seconds": round(time.perf_counter() - self.started, 1),
               **stats, "original_outcome": original["outcome"]}
        self.rows.append(row)
        score = (int(original["outcome"] == "success" or not self.require_original), stats["success_rate"], stats["mean_return"])
        if score > self.best_score:
            self.best_score = score
            self.model.save(self.output / "best_model")
        with (self.output / "learning_curve.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(self.rows)
        print(json.dumps({"validation": row, "best_success": self.best_score[1]}), flush=True)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=80000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--test-seed-start", type=int, default=20000)
    parser.add_argument("--initialize", type=Path, help="Optional DQN checkpoint for curriculum fine-tuning")
    parser.add_argument("--phase", choices=("rear-only", "mixed"), default="mixed")
    parser.add_argument("--output", type=Path, default=Path("outputs/basic_dqn"))
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Run training outside the sandbox with GPU access, or explicitly select --device cpu")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    probability = 0.0 if args.phase == "rear-only" else 0.35
    env = Monitor(MergeEnv(two_ahead_probability=probability), str(args.output / "train_monitor.csv"))
    model = DQN("MlpPolicy", env, learning_rate=1e-4 if args.initialize else 5e-4,
                buffer_size=100000, learning_starts=1500,
                batch_size=128, gamma=0.98, train_freq=4, gradient_steps=1,
                target_update_interval=750, exploration_fraction=0.5, exploration_final_eps=0.05,
                exploration_initial_eps=0.25 if args.initialize else 1.0,
                policy_kwargs={"net_arch": [128, 128]}, seed=args.seed, device=args.device, verbose=0)
    model.save(args.output / "untrained_model")
    if args.initialize:
        source = DQN.load(args.initialize, device=args.device)
        model.policy.load_state_dict(source.policy.state_dict())
        del source
    print(f"Training DQN for {args.steps} decisions on {model.device}", flush=True)
    started = time.perf_counter()
    callback = Validate(args.output, interval=5000, probability=probability)
    model.learn(total_timesteps=args.steps, callback=callback)
    model.save(args.output / "last_model")
    training_seconds = time.perf_counter() - started
    env.close()
    best = DQN.load(args.output / "best_model", device=args.device)
    untrained = DQN.load(args.output / "untrained_model", device=args.device)
    reports = {}
    details = {}
    # Held-out seeds are never used for checkpoint selection.
    for name, policy, mode in (("trained_dqn", best, "learned"), ("untrained_dqn", untrained, "learned"),
                               ("random_actions", None, "random"), ("immediate_merge", None, "immediate_merge")):
        results = [rollout(policy, seed, mode=mode, two_ahead_probability=probability)
                   for seed in range(args.test_seed_start, args.test_seed_start + 100)]
        details[name] = results
        reports[name] = summarize(results)
        print(name, json.dumps(reports[name]), flush=True)
    original = rollout(best, 0, original=True, record=True)
    # The first successful held-out seed with an untrained failure is a declared
    # illustrative selection. Aggregate metrics always include all 100 seeds.
    candidates = [r["seed"] for r, u in zip(details["trained_dqn"], details["untrained_dqn"])
                  if r["outcome"] == "success" and u["outcome"] != "success"]
    demo_seed = candidates[0] if candidates else args.test_seed_start
    videos = {"original": original, "trained": rollout(best, demo_seed, record=True, two_ahead_probability=probability),
              "untrained": rollout(untrained, demo_seed, record=True, two_ahead_probability=probability)}
    metrics = {"algorithm": "DQN", "training_seed": args.seed, "training_decisions": args.steps,
               "phase": args.phase, "two_ahead_probability": probability,
               "initial_checkpoint": str(args.initialize) if args.initialize else None,
               "selected_checkpoint_decisions": max(callback.rows, key=lambda row: (row["original_outcome"] == "success" or not callback.require_original, row["success_rate"], row["mean_return"]))["steps"],
               "training_seconds": training_seconds, "device": str(model.device),
               "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
               "validation_seeds": [1000, 1029], "test_seeds": [args.test_seed_start, args.test_seed_start + 99],
               "checkpoint_selection": ("original scene success, then validation success rate, then mean return"
                                        if callback.require_original else "validation success rate, then mean return"),
               "original_scene_used_for_validation": callback.require_original,
               "reports": reports, "original_scenario": {k: v for k, v in original.items() if k != "frames"},
               "demo_seed": demo_seed, "demo_selection": "first held-out success with untrained failure, else first test seed",
               "limitations": ["one road map", "custom step loop, not the full exercise evaluation",
                               "simple reactive IDM traffic", "geometric lane tracking", "no observation occlusion",
                               "one training seed", "no claim of solving the full exercise"]}
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (args.output / "evaluation_episodes.json").write_text(json.dumps(details, indent=2))
    (args.output / "demo_rollouts.json").write_text(json.dumps(videos, indent=2))
    print(f"Artifacts saved in {args.output}", flush=True)


if __name__ == "__main__":
    main()
