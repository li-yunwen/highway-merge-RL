"""A2C with fixed validation starts and one CSV row per training interval."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import A2C
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from highway_rl.rl.environment import MergeEnv
from highway_rl.rl.scenarios import sample_scenario, validation_cases

OUTPUT = Path(__file__).resolve().parents[2] / "outputs/a2c/merge"


def run_directory():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="Use the 440-update pilot directory")
    return OUTPUT / "pilot" if parser.parse_args().pilot else OUTPUT


def evaluate(model, env, scenario):
    obs, _ = env.reset(options={"scenario": scenario})
    total = 0
    actions = []
    while True:
        action, _ = model.predict(obs, deterministic=True)
        actions.append(str(int(action)))
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        if terminated or truncated:
            return dict(**info, reward=round(total, 4), actions=" ".join(actions))


class Diagnostics(BaseCallback):
    """Aggregate sampled actions, complete episodes and per-update losses."""

    def __init__(self, count):
        super().__init__()
        self.actions = np.zeros(count, dtype=int)
        self.returns = []
        self.losses = []
        self.completed = 0

    def _on_step(self):
        self.actions += np.bincount(self.locals["actions"].ravel(), minlength=len(self.actions))
        for info in self.locals["infos"]:
            if "episode" in info:
                self.returns.append(info["episode"]["r"])
                self.completed += info["status"] == "success"
        return True

    def _on_rollout_start(self):
        # The previous update finishes after the rollout-end callback.
        if self.returns or self.actions.sum():
            self.record_update()

    def record_update(self):
        log = self.logger.name_to_value
        self.losses.append([log["train/policy_loss"], log["train/value_loss"], -log["train/entropy_loss"]])

    def summary(self):
        self.record_update()
        policy, value, entropy = np.mean(self.losses, axis=0)
        return dict(train_return=np.mean(self.returns), train_success=self.completed / len(self.returns),
                    episodes=len(self.returns), actor_loss=policy, critic_loss=value, entropy=entropy,
                    **{f"action_{i}": n for i, n in enumerate(self.actions)})


def train(history, seed, steps=256_000, epochs=10, output=OUTPUT):
    torch.set_num_threads(1)
    env = DummyVecEnv([lambda: Monitor(MergeEnv(sample_scenario, history)) for _ in range(8)])
    model = A2C("MlpPolicy", env, n_steps=32, learning_rate=0.0003, gamma=0.99,
                ent_coef=0.02, normalize_advantage=True, seed=seed, device="cpu",
                policy_kwargs=dict(net_arch=[128, 128], activation_fn=torch.nn.ReLU))
    env.seed(seed * env.num_envs)
    cases = validation_cases()
    val_env = MergeEnv(sample_scenario, history)
    inputs = "history" if history else "current"
    path = output / f"{inputs}_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    best = -np.inf
    started = perf_counter()
    with path.with_suffix(".csv").open("w", newline="") as file:
        for epoch in range(epochs):
            stats = Diagnostics(env.action_space.n)
            model.learn(steps // epochs, callback=stats, reset_num_timesteps=epoch == 0, log_interval=None)
            metrics = stats.summary()
            results = [evaluate(model, val_env, s) for s in cases]
            score = np.mean([r["reward"] for r in results])
            if score > best:
                best = score
                model.save(path)
            row = dict(step=model.num_timesteps, **metrics, validation_return=score,
                       validation_success=np.mean([r["status"] == "success" for r in results]),
                       elapsed=round(perf_counter() - started, 1))
            if epoch == 0:
                writer = csv.DictWriter(file, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(path.name, row["step"], "success", round(metrics["train_success"], 3),
                  "entropy", round(metrics["entropy"], 3), "validation", round(score, 2),
                  row["elapsed"], "s", flush=True)
    env.close()
    return path
