"""Matched PD and A2C evaluations with frame-level controller diagnostics."""

import csv
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import A2C

from highway_rl.baselines.evaluate import run_scenario
from highway_rl.rendering.replay import continue_with_idm
from highway_rl.rl.environment import MergeEnv
from highway_rl.rl.features import FEATURES, features
from highway_rl.rl.scenarios import sample_scenario, test_cases
from highway_rl.rl.train import run_directory

ROOT = Path(__file__).resolve().parent


def motion(frames):
    return [[[round(v.x, 2), round(v.y, 2), round(v.psi, 4), round(v.vx, 2)]
             for v in frame.states] for frame in frames]


def metrics(info):
    return {k: info[k] for k in ("status", "elapsed", "merge_time", "completion_time")}


def pd_run(case):
    run = run_scenario(case)
    decisions = []
    for forecast, reference, commands in zip(run.forecasts, run.references, run.commands):
        gaps = None if forecast is None else {side: [round(gap, 2), car] for side, (gap, car) in forecast.items()}
        decisions.append([gaps, *reference, round(commands[0, 0], 2)])
    return dict(**metrics(run.metrics), idm=run.idm, frames=motion(run.frames), decisions=decisions,
                path=list(run.ego_path.coords), start=run.metrics["start_time"])


def rollout(case, model, history):
    env = MergeEnv(sample_scenario, history=history)
    obs, _ = env.reset(options={"scenario": case})
    windows, decisions = [], []
    while True:
        action = int(model.predict(obs, deterministic=True)[0])
        windows.append(obs)
        ids = [None] * 4
        snapshot = features(env.sim.observe(0), env.tracker, ids)
        slots = snapshot[8:].reshape(4, 8)
        traffic = [[round(float(dx)*60, 2), round(float(dv)*10, 2), car] if car else None
                   for car, (_, dx, _, dv, *_) in zip(ids, slots)]
        obs, _, done, timeout, info = env.step(action)
        decisions.append([action, env.tracker.offset, traffic])
        if done or timeout:
            break
    idm = continue_with_idm(env, info)
    return dict(**metrics(info), idm=idm, frames=motion(env.sim.frames), decisions=decisions,
                costs=[round(c, 5) for c in env.safety_costs]), np.array(windows)


@torch.no_grad()
def sensitivity(model, windows, actions):
    # Each row removes one traffic slot from every snapshot of the same decision.
    inputs = windows.reshape(-1, 4, FEATURES).copy()
    batch = np.repeat(inputs[:, None], 5, axis=1)
    for i in range(4):
        batch[:, i+1, :, 8+8*i:16+8*i] = 0
    obs = torch.from_numpy(batch.reshape(-1, 4*FEATURES))
    probabilities = model.policy.get_distribution(obs).distribution.probs.numpy().reshape(-1, 5, 9)
    assert np.array_equal(probabilities[:, 0].argmax(axis=1), actions)
    selected = probabilities[np.arange(len(actions)), :, actions] * 100
    return np.column_stack((selected[:, 0], selected[:, 1:] - selected[:, :1])).astype(float).round(3).tolist()


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def compare(suite, key, case):
    pd = pd_run(case)
    scores = [dict(case=key, suite=suite, policy="PD", **metrics(pd), clearance_cost=None)]
    runs, traces, choices = [], {}, {}
    for name, model in models.items():
        history = "history" in name
        run, windows = rollout(case, model, history)
        actions = tuple(d[0] for d in run["decisions"])
        # Identical commands from the same start need only one replay.
        if actions not in traces:
            traces[actions] = len(runs)
            runs.append(run)
        choices[name] = [traces[actions], sensitivity(model, windows, actions)]
        scores.append(dict(case=key, suite=suite, policy=name, **metrics(run),
                           clearance_cost=round(sum(run["costs"]), 3)))
    return dict(key=key, suite=suite, road=case.road, opening=case.opening_x,
                title=case.title, focus=case.focus, pd=pd, runs=runs, choices=choices), scores


def main():
    global models
    torch.set_num_threads(1)
    models = {path.stem: A2C.load(path, device="cpu") for path in sorted(OUTPUT.glob("*.zip"))}
    with get_context("fork").Pool(8) as pool:
        results = pool.starmap(compare, test_cases())
    cases = [case for case, _ in results]
    scores = [row for _, group in results for row in group]
    write_csv(ROOT / "results.csv", scores)
    (ROOT / "data.js").write_text("const comparisons=" + json.dumps(cases, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    OUTPUT = run_directory()
    main()
