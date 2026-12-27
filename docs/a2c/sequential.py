"""Render the actual PD reference and measured position at each A2C decision."""

import csv
import json
from pathlib import Path
from multiprocessing import get_context
from statistics import mean

import torch
from stable_baselines3 import A2C

from highway_rl.drivers.traffic import DriverParameters
from highway_rl.rendering.replay import continue_with_idm, render
from highway_rl.rl.environment import MergeEnv
from highway_rl.rl.scenarios import sample_scenario, test_cases
from highway_rl.rl.train import evaluate, run_directory
from highway_rl.simulation.scenarios import Scenario, TrafficCar

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def replay(case, commands, key, caption, policy=None):
    model = A2C.load(OUTPUT / policy, device="cpu") if policy else None
    env = MergeEnv(sample_scenario, history=bool(policy and policy.startswith("history")))
    obs, _ = env.reset(options={"scenario": case})
    probabilities = []
    actions, phases, plans, offsets = [], [], [], []
    for action in commands:
        if model:
            probs = model.policy.get_distribution(torch.from_numpy(obs[None])).distribution.probs[0]
            assert int(probs.argmax()) == action
            probabilities.append(probs.tolist())
        previous = env.tracker.offset
        obs, _, done, timeout, info = env.step(action)
        offset = env.tracker.offset
        if env.first_allowed is None:
            phase = "Solid divider"
        elif offset > previous:
            phase = "Toward target"
        elif offset < previous:
            phase = "Toward source"
        else:
            phase = "Hold reference"
        actions.append(action)
        offsets.append(offset)
        phases.append(phase)
        plans.append((env.tracker.route, f"{phase} · {offset:.1f} m"))
        if done or timeout:
            break
    idm = continue_with_idm(env, info)
    actual = [round(3.5 - frame.states[0].y, 3) for frame in env.sim.frames]
    focus, _ = render(env, case, actions, key, info, ROOT / "assets", plans, idm)
    return dict(idm=idm, duration=round(env.sim.time, 1), key=key, case=case.identifier, caption=caption, actions=actions, phases=phases,
                offsets=offsets, actual=actual, focus=focus, probabilities=probabilities,
                costs=[round(c, 7) for c in env.safety_costs], **info)


def evaluate_policy(path):
    model = A2C.load(path, device="cpu")
    env = MergeEnv(sample_scenario, history=path.stem.startswith("history"))
    return [dict(policy=path.stem, suite=suite, case=key, **evaluate(model, env, case))
            for suite, key, case in test_cases()]


def main():
    (ROOT / "assets").mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with get_context("fork").Pool(6) as pool:
        groups = pool.map(evaluate_policy, sorted(OUTPUT.glob("*.zip")))
    rows = [row for group in groups for row in group]
    with (ROOT / "sequential.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    car = TrafficCar(-70, 8, DriverParameters(desired_speed=8, go_first=4))
    case = Scenario("Parallel lanes", "sample", "", "", -70, 8, (car,), "parallel")
    commands = [1]*6 + [4] + [1]*3 + [6] + [0]*2 + [1]*3 + [5]*3 + [4]*21
    clips = [replay(case, commands, "seq_demo", "Scripted demonstration")]
    notes = [["Lateral retreat", "At 3 s Ego moves its reference 0.5 m toward the divider. At 5 s it returns to center and brakes. At 8 s it starts seven consecutive steps toward the target."]]
    cases = {key: case for _, key, case in test_cases()}
    for policy, key in selections:
        row = next(r for r in rows if r["policy"] == policy and r["case"] == key)
        inputs, seed = policy.split("_")
        caption = f"A2C · {inputs} · seed {seed}"
        clip = replay(cases[key], map(int, row["actions"].split()), f"seq_{policy}_{key}", caption, policy)
        assert clip["status"] == row["status"] and clip["elapsed"] == float(row["elapsed"])
        clip["case"] = key
        clips.append(clip)
        notes.append([f"{inputs.title()} · {key}", f'{cases[key].road.title()} road. '
                      f'{clip["pauses"]} intermediate holds and {clip["retreats"]} steps toward the source lane.'])
    summary = []
    for policy in sorted({r["policy"] for r in rows}):
        group = [r for r in rows if r["policy"] == policy]
        wins = [sum(r["suite"] == suite and r["status"] == "success" for r in group)
                for suite in ("unseen", "fixed")]
        counts = [sum(int(r[k]) > 0 for r in group) for k in ("pauses", "retreats")]
        times = [float(r["merge_time"]) for r in group if r["merge_time"]]
        average = f"{mean(times):.2f} s" if times else "—"
        with (OUTPUT / f"{policy}.csv").open() as log:
            epochs = list(csv.DictReader(log))
            best = max(epochs, key=lambda row: float(row["validation_return"]))
        summary.append([policy.replace("_", " · "), f"{int(best['step']):,}", *wins, average, *counts, sum(r["status"] == "collision" for r in group)])
    data = dict(trainingSteps=int(epochs[-1]["step"]), clips=clips, descriptions=notes, results=summary)
    (ROOT / "sequential.js").write_text("const " + ",\n".join(f"{k}={json.dumps(v)}" for k, v in data.items()) + ";\n")


if __name__ == "__main__":
    OUTPUT = run_directory()
    selections = [("current_0", "simple_04"), ("history_2", "simple_04"),
                  ("history_0", "3"), ("current_1", "crowded_03"), ("history_1", "6"),
                  ("current_2", "1"), ("current_2", "crowded_04")]
    main()
