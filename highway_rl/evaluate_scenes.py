"""Test frozen DQN checkpoints on all configured scenes, saving every outcome."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from stable_baselines3 import DQN

from highway_rl.scenes import SceneEnv, scene_specs
from highway_rl.train import summarize


def run_episode(env, model, *, seed, perturb, record):
    obs, info = env.reset(seed=seed, options={"perturb": perturb})
    frames = [env.snapshot()] if record else []
    total = 0.0
    while True:
        action = int(model.predict(obs, deterministic=True)[0]) if model is not None else 4
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        if record:
            frames.append(env.snapshot())
        if terminated or truncated:
            break
    return {"seed": seed, "perturbed": perturb, **info, "return": total,
            "reset_attempts": env.reset_attempts, "frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=50000)
    parser.add_argument("--output", type=Path, default=Path("outputs/more_scenes"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.variants < 1:
        parser.error("--variants must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not accessible here; run from a GPU-enabled terminal or explicitly select --device cpu")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    paths = {"mixed_dqn": Path("outputs/basic_dqn/best_model.zip"),
             "gap_dqn": Path("outputs/basic_dqn_initial/best_model.zip"),
             "untrained": Path("outputs/basic_dqn/untrained_model.zip")}
    hashes = {key: hashlib.sha256(file.read_bytes()).hexdigest() for key, file in paths.items()}
    policies = {key: DQN.load(file, device=args.device) for key, file in paths.items()}
    policies["immediate_merge"] = None
    episodes, clips, rows = [], {}, []
    for spec in scene_specs():
        env = SceneEnv(spec)
        scene_report = {"scene": spec.key, "scenario": spec.scenario, "level": spec.level,
                        "traffic_count": len(spec.other_indices), "policies": {}}
        scene_clips = {"policies": {}}
        for name, policy in policies.items():
            nominal = run_episode(env, policy, seed=98, perturb=False, record=True)
            scene_clips["metadata"] = env.scene_metadata()
            scene_clips["policies"][name] = nominal
            variants = [run_episode(env, policy, seed=seed, perturb=True, record=False)
                        for seed in range(args.seed_start, args.seed_start + args.variants)]
            report = {"nominal": {k: v for k, v in nominal.items() if k != "frames"},
                      "perturbations": summarize(variants)}
            scene_report["policies"][name] = report
            for result in [nominal, *variants]:
                episodes.append({"scene": spec.key, "policy": name,
                                 **{k: v for k, v in result.items() if k != "frames"}})
            rows.append({"scene": spec.key, "scenario": spec.scenario, "level": spec.level,
                         "traffic_count": len(spec.other_indices), "policy": name,
                         "nominal_outcome": nominal["outcome"], "nominal_time": nominal["time"],
                         **{f"perturbed_{key}": value for key, value in summarize(variants).items()}})
            print(f"{spec.key} {name}: nominal={nominal['outcome']} at {nominal['time']:.1f}s; "
                  f"variants={report['perturbations']['success_rate']:.0%} success, "
                  f"{report['perturbations']['collision_rate']:.0%} collisions", flush=True)
        clips[spec.key] = scene_clips
        env.close()
        # Save partial results after each scene so long runs are reviewable.
        (args.output / "episodes.json").write_text(json.dumps(episodes, indent=2))
        (args.output / "nominal_rollouts.json").write_text(json.dumps(clips))
        scene_file = args.output / f"{spec.key}.json"
        scene_file.write_text(json.dumps(scene_report, indent=2))
    with (args.output / "results.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    after = {key: hashlib.sha256(file.read_bytes()).hexdigest() for key, file in paths.items()}
    assert hashes == after, "An evaluated checkpoint changed"
    report = {"scene_count": len(clips), "new_scene_count": len(clips) - 1,
              "episodes": len(episodes), "variants_per_scene": args.variants,
              "variant_seeds": [args.seed_start, args.seed_start + args.variants - 1],
              "checkpoint_sha256": hashes, "checkpoint_paths": {k: str(v) for k, v in paths.items()},
              "device": str(policies["mixed_dqn"].device), "retrained": False,
              "policies": {name: {"nominal": summarize([r for r in episodes if r['policy'] == name and not r['perturbed']]),
                                   "perturbed": summarize([r for r in episodes if r['policy'] == name and r['perturbed']]),
                                   "unseen_nominal": summarize([r for r in episodes if r['policy'] == name and not r['perturbed'] and r['scene'] != 'level1_scene1']),
                                   "unseen_perturbed": summarize([r for r in episodes if r['policy'] == name and r['perturbed'] and r['scene'] != 'level1_scene1'])}
                           for name in policies},
              "per_scene": [json.loads((args.output / f"{key}.json").read_text()) for key in clips],
              "adapters": ["connected lanelet paths", "road-relative input coordinates",
                           "left/right input reflection", "two fixed target-traffic identity slots"],
              "road_tolerance_m": 0.001,
              "perturbations": "longitudinal positions +/-2m; speeds +/-10%; reject invalid initial ego overlap/offroad",
              "limitations": ["custom simulation loop and simple IDM traffic", "no occlusion",
                              "only two traffic vehicles are represented in policy inputs; all configured vehicles are simulated",
                              "ego-only collision checks", "nominal ZAM scene was already used for validation",
                              "perturbations are correlated variations, not new independent road maps",
                              "not the official full exercise score"]}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["policies"], indent=2), flush=True)
    print(f"Saved scene evaluation to {args.output}", flush=True)


if __name__ == "__main__":
    main()
