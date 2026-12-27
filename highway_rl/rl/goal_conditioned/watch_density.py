"""Evaluate completed Mixed -10 checkpoints independently of the training process."""
import argparse
import csv
from collections import Counter
from functools import partial
from multiprocessing import Pool
from statistics import mean
from time import sleep

import torch

from .config import CHUNK, EXTENDED_M, LOW, LR_START_M, MIXED, TOTAL_M, VALIDATION, WORKERS, checkpoint
from highway_rl.rl.goal_conditioned.evaluate import evaluate, write_csv


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr', action='store_true')
    parser.add_argument('--baseline', action='store_true')
    args = parser.parse_args()
    lr = args.lr
    root = LOW if lr else MIXED
    policy = "learning-rate" if lr else "mixed"
    folder = root / "validation_dense"
    folder.mkdir(parents=True, exist_ok=True)
    summary = []
    stages = range(LR_START_M, EXTENDED_M + 1) if lr or args.baseline else range(TOTAL_M, EXTENDED_M + 1, 5)
    for m in stages:
        path = folder / f"{m}m.csv"
        if not path.exists():
            while not checkpoint(policy, m).exists():
                sleep(10)
            print(f"Evaluating {m}M", flush=True)
            job = partial(evaluate, policies=(policy,), million=m, levels=(2,))
            with Pool(WORKERS) as pool:
                batches = pool.map(job, VALIDATION[::CHUNK])
            write_csv(path, [row for batch in batches for trips, _ in batch for row in trips])
        with path.open() as f:
            rows = list(csv.DictReader(f))
        counts = Counter(r["status"] for r in rows)
        times = [float(r["seconds"]) for r in rows if r["status"] == "success"]
        result = dict(million=m, success_rate=len(times)/len(rows),
                      **{k: counts[k] for k in ("success", "collision", "departure", "miss", "timeout")},
                      seconds=mean(times) if times else None)
        print(result, flush=True)
        summary.append(result)
        with (folder / ('summary_90_100.csv' if args.baseline else 'summary.csv')).open("w") as f:
            writer = csv.DictWriter(f, result)
            writer.writeheader()
            writer.writerows(summary)


if __name__ == "__main__":
    main()
