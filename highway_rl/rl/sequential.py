"""Train and evaluate reversible, incremental lateral control."""

import csv
from itertools import product
from multiprocessing import Pool

from stable_baselines3 import A2C

from highway_rl.rl.environment import MergeEnv
from highway_rl.rl.scenarios import sample_scenario, test_cases
from highway_rl.rl.train import OUTPUT, evaluate, run_directory, train


def run(history, seed, options):
    path = train(history, seed, **options)
    model = A2C.load(path, device="cpu")
    env = MergeEnv(sample_scenario, history)
    return [dict(policy=path.name, suite=suite, case=key, **evaluate(model, env, case))
            for suite, key, case in test_cases()]


if __name__ == "__main__":
    output = run_directory()
    options = dict(steps=112_640, epochs=11, output=output) if output != OUTPUT else {}
    with Pool(6) as pool:
        results = pool.starmap(run, product((False, True), range(3), [options]))
    with (output / "results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0][0])
        writer.writeheader()
        for rows in results:
            writer.writerows(rows)
