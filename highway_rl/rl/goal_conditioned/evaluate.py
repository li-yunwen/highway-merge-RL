"""Evaluate frozen goal-conditioned actors on matched roads and goals on CPU."""
import argparse
import csv
from functools import partial
from multiprocessing import Pool

import numpy as np
import torch

from highway_rl.simulation.evaluation_sampling import road
from . import ablations
from .config import (
    CHUNK, DENSE, DENSITIES, HELDOUT, POLICIES, STARTS,
    STATUS, TARGETS, TASKS_PER_ROAD, TOTAL_M, TRAFFIC, VALIDATION, VARIANTS, WORKERS,
    checkpoint, destination, is_crossing, mixed_dense_table,
)
from .replay import actor, drive
from .scenarios import environment, inputs


@torch.inference_mode()
def evaluate(start, *, policies, million, levels, trajectories=False, crossing=False):
    scenario = inputs(start)
    batches = []
    for level in levels:
        rows, tracks = [], []
        for policy in policies:
            model = actor(million, policy)
            env = environment(start, level, scenario)
            states = []

            def record(e, a, rate):
                states.append(e.ego.T.clone())

            visible, stopped = drive(env, model, record if trajectories or crossing else None)
            if states:
                states = torch.stack(states).numpy()
            for j, ticks in enumerate(env.tick.tolist()):
                offset, task = divmod(j, TASKS_PER_ROAD)
                origin, target = divmod(task, len(TARGETS))
                trip = dict(
                    road=start + offset, origin=STARTS[origin], target=TARGETS[target],
                    goal_x=env.goal_x[j].item(), status=STATUS[env.status[j].item()],
                    seconds=ticks / 10,
                )
                if crossing:
                    path = states[:ticks + 1, j]
                    slew = np.diff(np.diff(path[:, 4]) * 10) * 10
                    rows.append(dict(checkpoint=million, **trip, y=path[-1, 1],
                                     slew=np.sqrt(np.mean(slew**2)) if len(slew) else np.nan))
                else:
                    rows.append(dict(policy=POLICIES[policy][1], density=DENSITIES[level], **trip,
                                     distance=env.ego[0, j].item(), visible=visible[j].item() / ticks,
                                     stopped=stopped[j].item() / ticks))
                if trajectories:
                    tracks.append(states[:ticks + 1, j].astype(np.float32))
        batches.append((rows, tracks))
    return batches


def write_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def run(policies, million, split, traffic, trajectories=False):
    path = destination(policies, million, split, traffic)
    levels = range(len(TRAFFIC)) if traffic == "all" else (TRAFFIC.index(traffic),)
    seeds = VALIDATION if split == "validation" else HELDOUT
    crossing = is_crossing(policies, split, traffic)
    job = partial(evaluate, policies=policies, million=million, levels=levels,
                  trajectories=trajectories, crossing=crossing)
    torch.set_num_threads(1)
    with Pool(WORKERS) as pool:
        if split == "validation":
            # Rebuild the seeded validation roads and check any saved traffic before replay.
            for name, data in zip(("roads", "traffic"), zip(*pool.map(road, VALIDATION))):
                cache_path = DENSE / f"{name}.npy"
                if cache_path.exists():
                    np.testing.assert_array_equal(np.load(cache_path), np.asarray(data))
                else:
                    cache_path.parent.mkdir(exist_ok=True, parents=True)
                    np.save(cache_path, np.asarray(data))
        chunks = []
        for i, batch in enumerate(pool.imap(job, seeds[::CHUNK]), 1):
            chunks.append(batch)
            if i % 10 == 0:
                print(f"{i * CHUNK} / {len(seeds)} roads", flush=True)

    # Matched tables group by density first. Held-out tables group by road chunk first.
    groups = zip(*chunks) if len(policies) == 2 else chunks
    rows, tracks = [], []
    for group in groups:
        for trips, paths in group:
            rows.extend(trips)
            tracks.extend(paths)
    # Dense trajectories are indexed within the dense subset, even when the
    # existing results table also contains empty and sparse roads.
    table = path
    if policies == ("mixed",) and traffic == "dense":
        table = mixed_dense_table(million, split)
        if table.is_file():
            with table.open() as f:
                dense = (r for r in csv.DictReader(f) if r["density"] == DENSITIES[levels[0]])
                for row, old in zip(rows, dense, strict=True):
                    if any(str(v) != old[k] for k, v in row.items()):
                        raise ValueError(f"Dense replay differs from {table} at {row}")
    path.parent.mkdir(exist_ok=True, parents=True)
    if tracks:
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **{str(i): t for i, t in enumerate(tracks)})
        tmp.replace(path.with_suffix(".npz"))
    if table == path:
        write_csv(path, rows)
    print(f"{len(rows):,} trials in {table}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("dense", "mixed", "both"), default="dense",
                        help="Training distribution (default dense). Both compares dense and mixed.")
    parser.add_argument("--million", type=int,
                        help="Checkpoint in millions (default 60, or 100 for the learning-rate ablation).")
    parser.add_argument("--split", choices=("validation", "heldout"), default="validation",
                        help="Roads 0-999 (default) or 1000-1999.")
    parser.add_argument("--traffic", choices=(*TRAFFIC, "all"),
                        help="Test traffic. Defaults to dense for the dense policy and learning-rate ablation, all otherwise.")
    parser.add_argument("--save-trajectories", action="store_true",
                        help="Save one ego trajectory per CSV row in an adjacent NPZ file.")
    parser.add_argument("--ablation", choices=tuple(VARIANTS),
                        help="Pair the mixed baseline with this variant at the same checkpoint.")
    args = parser.parse_args()
    if args.ablation:
        if args.policy != "mixed":
            parser.error("--ablation requires --policy mixed")
        policies, million, traffic = ablations.comparison(args.ablation, args.million, args.traffic)
    else:
        policies = ("dense", "mixed") if args.policy == "both" else (args.policy,)
        million = TOTAL_M if args.million is None else args.million
        traffic = args.traffic or ("dense" if args.policy == "dense" else "all")
    for policy in policies:
        path = checkpoint(policy, million)
        if not path.is_file():
            parser.error(f"Missing checkpoint {path}")
    run(policies, million, args.split, traffic, args.save_trajectories)


if __name__ == "__main__":
    main()
