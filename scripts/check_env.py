"""Smoke-check the simulator dependencies and both intended RL algorithms."""

import argparse
import os
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

# Keep plots and caches outside the preserved baseline, including on headless hosts.
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".uv-cache" / "matplotlib"))

import gymnasium as gym
import numpy as np
import torch
from commonroad_dc import pycrcc
from dg_commons.sim.models.vehicle import VehicleCommands, VehicleModel, VehicleState
from dg_commons.sim.scenarios import load_commonroad_scenario
from dg_commons.sim.simulator import Simulator
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for name in ("numpy", "torch", "gymnasium", "stable-baselines3", "sb3-contrib", "dg-commons"):
        print(f"{name}: {version(name)}", flush=True)

    assert torch.version.cuda is not None, "Expected a CUDA-enabled PyTorch build"
    cuda_available = torch.cuda.is_available()
    print(f"CUDA runtime: {torch.version.cuda}; GPU accessible: {cuda_available}", flush=True)
    if args.device == "cuda" and not cuda_available:
        raise RuntimeError("CUDA is not accessible from this process. Run from a GPU-enabled terminal.")
    device = "cuda" if args.device == "cuda" or (args.device == "auto" and cuda_available) else "cpu"
    if device == "cuda":
        matrix = torch.ones((32, 32), device=device)
        assert torch.allclose(matrix @ matrix, matrix * 32)
        torch.cuda.synchronize()
        print(f"GPU computation OK: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Training check device: {device}", flush=True)

    # Exercise the native collision extension and bicycle-model integration.
    assert pycrcc.RectOBB(1, 1, 0, 0, 0).collide(pycrcc.RectOBB(1, 1, 0, 0.5, 0))
    model = VehicleModel.default_car(VehicleState(x=0, y=0, psi=0, vx=10, delta=0))
    model.update(VehicleCommands(acc=0, ddelta=0), Decimal("0.1"))
    assert np.isclose(model.get_state().x, 1.0)
    assert callable(Simulator.run)

    # Read scenario data directly; never import or execute the PID package.
    scenarios = ROOT / "student-group-pdm4ar-2024hs-ex12-tailgaters-master/src/pdm4ar/exercises_def/ex12"
    scenario, _ = load_commonroad_scenario("ZAM_Zip-1_64_T-1", str(scenarios))
    assert scenario.dynamic_obstacles
    print(f"Simulator OK; loaded {len(scenario.dynamic_obstacles)} scenario vehicles", flush=True)

    # A tiny update catches API and dependency incompatibilities beyond imports.
    for algorithm, policy in ((PPO, "MlpPolicy"), (RecurrentPPO, "MlpLstmPolicy")):
        env = gym.make("CartPole-v1")
        try:
            learner = algorithm(policy, env, n_steps=32, batch_size=32, n_epochs=1, seed=0, device=device)
            learner.learn(total_timesteps=32)
            obs, _ = env.reset(seed=0)
            action, _ = learner.predict(obs, deterministic=True)
            assert env.action_space.contains(action)
        finally:
            env.close()
        print(f"{algorithm.__name__}: training and inference OK", flush=True)

    print("Environment check passed. Highway Gymnasium wrapper is the next implementation step.")


if __name__ == "__main__":
    main()
