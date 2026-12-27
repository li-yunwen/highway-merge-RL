"""Train goal-conditioned A2C on dense or mixed traffic with seed 0."""
import argparse
import csv
from time import perf_counter

import torch

from highway_rl.rl.checkpoint import MILLION, restore, save
from .ablations.collision_penalty.training import CollisionRollout
from .ablations.learning_rate import training as learning_rate
from .config import (
    CHECKPOINT_DECISIONS, COLLISION_OUT, DENSE, EXTENDED_M, LOW, MIXED, N, TOTAL_M, VARIANTS, checkpoint,
)
from highway_rl.rl.goal_conditioned.rollout import DensityRollout, GoalRollout


def train(folder=DENSE, collector=GoalRollout, *, num_envs=N, budget=TOTAL_M * MILLION):
    folder.mkdir(parents=True, exist_ok=True)
    c = collector(num_envs)
    latest = max(folder.glob("state_*.pt"), key=lambda p: int(p.stem.split("_")[1]), default=None)
    total, pending = restore(c, latest) if latest else (0, 0)
    print(f"Starting at {total:,} decisions, {pending} buffered steps")
    if total >= budget:
        return

    log = folder / "training.csv"
    rows = []
    if log.exists():
        with log.open() as f:
            rows = [r for r in csv.DictReader(f) if int(r["decisions"]) <= total]
    start, initial = perf_counter(), total
    with log.open("w") as f:
        writer = None
        while total < budget:
            # Million-decision boundaries can fall inside a rollout.
            count = min(c.steps - pending, (CHECKPOINT_DECISIONS - total % CHECKPOINT_DECISIONS) // c.num_envs)
            c.collect(count)
            pending += count
            total += count * c.num_envs
            if pending == c.steps or total == budget:
                stats = c.learn(pending)
                pending = 0
                rate = (total - initial) / (perf_counter() - start)
                row = dict(decisions=total, decisions_per_s=round(rate), **stats)
                if writer is None:
                    writer = csv.DictWriter(f, row)
                    writer.writeheader()
                    writer.writerows(rows)
                writer.writerow(row)
                if total // 100000 != (total - count * c.num_envs) // 100000:
                    f.flush()
                    print(f"{total:,} decisions, {rate:.0f} decisions/s")
            if total % CHECKPOINT_DECISIONS == 0:
                f.flush()
                save(c, total, pending, folder)
                print(f"Saved {total:,}, buffered steps {pending}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traffic", choices=("dense", "mixed"), default="dense",
                        help="Train to 60M decisions in dense (default) or mixed traffic.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extend", action="store_true",
                      help="Continue the 60M mixed run to 100M decisions.")
    mode.add_argument("--ablation", choices=tuple(VARIANTS),
                      help="Mixed traffic only. Use a -30 collision penalty for 60M or "
                           "reduce the learning rate to 3e-5 from 90M to 100M.")
    args = parser.parse_args()
    if args.traffic == "dense" and (args.extend or args.ablation):
        parser.error("--extend and --ablation require --traffic mixed")

    budget = TOTAL_M * MILLION
    if args.traffic == "dense":
        folder, collector = DENSE, GoalRollout
    elif args.ablation == "collision-penalty":
        folder, collector = COLLISION_OUT, CollisionRollout
    elif args.ablation == "learning-rate":
        learning_rate.prepare()
        folder, collector = LOW, learning_rate.MeasuredRollout
        budget = EXTENDED_M * MILLION
    else:
        folder, collector = MIXED, DensityRollout
        if args.extend:
            if not checkpoint("mixed", TOTAL_M).is_file():
                parser.error("Run --traffic mixed to 60M before using --extend")
            budget = EXTENDED_M * MILLION

    torch.set_num_threads(1)
    print(torch.cuda.get_device_name(), folder, f"target {budget:,} decisions")
    with torch.cuda.stream(torch.cuda.Stream()):
        train(folder, collector, budget=budget)


if __name__ == "__main__":
    main()
