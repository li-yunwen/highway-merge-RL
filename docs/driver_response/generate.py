"""Frozen policies under matched driver preferences."""

import csv
import json
from multiprocessing import get_context
from pathlib import Path

import torch
from stable_baselines3 import A2C

from highway_rl.baselines.evaluate import run_scenario
from highway_rl.drivers.traffic import DriverParameters
from highway_rl.rendering.replay import continue_with_idm
from highway_rl.rl.environment import MergeEnv
from highway_rl.rl.scenarios import sample_scenario
from highway_rl.rl.train import run_directory
from highway_rl.simulation.scenarios import Scenario, TrafficCar

ROOT = Path(__file__).resolve().parent
RESPONSES = {"yield": -4, "hold": 0, "first": 4}


def scenario(offset, response, speed):
    preference = RESPONSES[response]
    params = DriverParameters(desired_speed=speed, yielding=max(0, -preference), go_first=max(0, preference))
    car = TrafficCar(-70 + offset, speed, params)
    return Scenario(response, "matched", "", "", -70, 8, (car,), "parallel")


@torch.no_grad()
def simulate(case, policy, model):
    if policy == "PD":
        run = run_scenario(case)
        frames, info, idm = run.frames, run.metrics, run.idm
        decisions = [[round(f.time, 1), role, car, round(float(cmd[0, 0]), 2)]
                     for f, (role, car), cmd in zip(frames, run.references, run.commands)]
    else:
        env = MergeEnv(sample_scenario, history="history" in policy)
        obs, _ = env.reset(options={"scenario": case})
        decisions = []
        while True:
            probs = model.policy.get_distribution(torch.from_numpy(obs[None])).distribution.probs[0]
            action = int(probs.argmax())
            probability = round(float(probs[action])*100, 3)
            t = round(env.sim.time, 1)
            obs, _, done, timeout, info = env.step(action)
            decisions.append([t, action, env.tracker.offset, probability])
            if done or timeout:
                break
        idm = continue_with_idm(env, info)
        frames = env.sim.frames
    motion = [[[round(s.x, 3), round(s.y, 3), round(s.psi, 4), round(s.vx, 3)]
               for s in f.states] for f in frames]
    metrics = {k: info[k] for k in ("status", "start_time", "elapsed", "merge_time", "completion_time")}
    replay = dict(**metrics, idm=idm, frames=motion, decisions=decisions)
    if policy != "PD":
        replay["costs"] = [round(c, 5) for c in env.safety_costs]
    return replay


def run_group(offset, speed):
    rows = []
    group = {}
    for policy in [*models, "PD"]:
        runs = {}
        for response in RESPONSES:
            run = simulate(scenario(offset, response, speed), policy, models.get(policy))
            runs[response] = run
            metrics = {k:v for k,v in run.items() if k not in ("frames","decisions","costs","idm")}
            rows.append(dict(speed=speed, offset=offset, policy=policy, response=response, **metrics,
                             actions=" ".join(str(d[1]) for d in run["decisions"]) if policy!="PD" else ""))
        # The driver cannot distinguish the runs until Ego starts moving laterally.
        start = runs["hold"]["start_time"] or 0
        prefix = round(start * 10) + 1
        assert all(run["frames"][:prefix] == runs["hold"]["frames"][:prefix] for run in runs.values())
        group[policy] = runs
    return (speed, offset), group, rows


def main():
    global models
    torch.set_num_threads(1)
    models = {path.stem: A2C.load(path, device="cpu") for path in sorted(OUTPUT.glob("*.zip"))}
    rows, examples = [], {}
    with get_context("fork").Pool(5) as pool:
        for (speed, offset), group, records in pool.starmap(run_group, [(d, v) for v in (8, 12) for d in range(-5, 0)]):
            examples.setdefault(speed, {})[offset] = group
            rows.extend(records)
    with (ROOT / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "data.js").write_text("const trials=" + json.dumps(examples, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    OUTPUT = run_directory()
    main()
