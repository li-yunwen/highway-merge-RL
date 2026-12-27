"""Refresh the figure data from the project's logs and frozen CPU replay."""

import csv
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def goal_rates(log):
    """Group completed trips by the final decision of each rollout."""
    rows = read(log)
    outcomes = ("success", "collision", "offroad", "timeout", "miss")
    windows = (np.array([int(r["decisions"]) for r in rows]) - 1) // 500_000
    counts = np.array([
        np.bincount(windows, weights=[float(r[k]) for r in rows]) for k in outcomes
    ])
    decisions = (np.arange(counts.shape[1]) + 1) * 500_000
    return np.vstack((decisions, 100 * counts[:2] / counts.sum(axis=0)))


def main():
    # The project evaluator resolves checkpoint paths relative to the Highway root.
    root = HERE.parents[2]
    sys.path.insert(0, str(root))
    os.chdir(root)

    from highway_rl.rl.merging.evaluate import MODELS, drive, roads
    from highway_rl.rl.goal_conditioned.config import DENSE, MIXED

    torch.set_num_threads(1)
    # Road 1724 is index 24 in the evaluation batch starting at 1700.
    scene = roads(1700)
    i = 24
    p = Path("outputs/merging_a2c")
    ref = {
        x["model"]: x
        for x in read(p / "episodes.csv")
        if x["road"] == "1724" and x["seed"] == "2" and x["split"] == "heldout"
    }
    data = {}
    for m in MODELS:
        e, ts = drive(scene, m, 2, [i])
        trace = ts[i]
        x, y, psi, v, _d = np.stack([x[0] for x in trace]).T
        cars = np.stack([x[3][0, :] for x in trace])
        f = np.argmin(np.where((cars[0] < 0), -cars[0], np.inf))
        t = np.arange(len(trace)) / 10
        assert t[-1] == float(ref[m]["seconds"]) and ref[m]["status"] == "success"
        print(
            m, "ramp", round(float(e.entry[i]), 2), "closest", cars[0][abs(cars[0]) < 60].round(3)
        )
        rel = x - cars[:, f]
        print(
            " t   x   y    v    dx  ",
            np.vstack([t, x, y, v, rel]).T[list(range(0, len(t) - 1, 5)) + [-1]].round(2),
            sep="\n",
        )
        data[m] = np.array([t, x, y, v, rel])
        data[m + "_psi"] = psi
        if m == "hybrid":
            # The tracker keeps the same 31 cubic samples from commitment to termination.
            data["hybrid_path"] = e.path[i, :, 1:32].T.numpy().copy()
        stats = []
        for seed in range(3):
            r = read(p / f"seed_{seed}" / m / "training.csv")
            s = (
                np.array(
                    [
                        [float(row[k]) for k in ["success", "timeout", "collision", "offroad"]]
                        for row in r
                    ]
                )
                .reshape(50, 50, 4)
                .sum(1)
            )
            stats.append(100 * s[:, 0] / s.sum(1))
        stats = np.array(stats)
        print(
            "FIRST/LAST means",
            stats.mean(0)[[0, -1]],
            "first90",
            np.argmax(stats.mean(0) >= 90) * 50 + 50,
        )
        data[m + "stat"] = stats

    data["goal_dense"] = goal_rates(DENSE / "training.csv")
    data["goal_mixed"] = goal_rates(MIXED / "training.csv")

    # Fixed-state responses used for the masking plot.
    a = np.load(DENSE / "empty_probes.npz")
    u = a["subset"]
    # Two rows for the masking figure, with one entry per mask in the original bit order.
    acceleration = u[:, :, 0]
    data["mask_points"] = np.vstack((acceleration.mean(1), (acceleration < 0).mean(1) * 100))
    print("buffer", np.bincount(a["count"].astype(int)))
    s = []
    for n in range(4, -1, -1):
        mask = [k for k in range(16) if k.bit_count() == n]
        acc = u[mask, :, 0]
        s.append(
            [
                n,
                acc.mean(),
                100 * (acc < 0).mean(),
                acc.mean(1).min(),
                acc.mean(1).max(),
                100 * (acc < 0).mean(1).min(),
                100 * (acc < 0).mean(1).max(),
            ]
        )
        print("visible/acc/brake/position-specific ranges", np.round(s[-1], 3))
    data["masks"] = np.array(s)

    # Cross-check the reported empty-road and paired trial counts.
    e = np.load(DENSE / "empty_drives.npz")["ends"]
    for name, status in [
        ("dense", np.load(DENSE / "audit_60m.npz")["traffic_end"][:, 0]),
        ("empty", e[0, :, 0]),
        ("right-behind", e[4, :, 0]),
        ("lateral", np.load(DENSE / "without_lateral_velocity.npy")[:, 0]),
    ]:
        print(name, np.bincount(status.astype(int), minlength=6))
    print("brakes final empty", ((e[0, :, 0] == 5) & (e[0, :, 6] < 0.1)).sum())
    r = read(MIXED / "heldout_94m/mixed.csv")
    for dd in ("Empty", "Sparse", "Original", "All"):
        pairs = defaultdict(list)
        for row in r:
            if dd != "All" and row["density"] != dd:
                continue
            pairs[(row["road"], row["density"], row["origin"])].append(row)
        assert all(
            len(v) == 2
            and len({x["target"] for x in v}) == 2
            and v[0]["goal_x"] == v[1]["goal_x"]
            for v in pairs.values()
        )
        c = Counter(sum(y["status"] == "success" for y in pair) for pair in pairs.values())
        print(
            dd,
            c,
            round(100 * (2 * c[2] + c[1]) / len(pairs) / 2, 4),
            round(100 * c[2] / len(pairs), 4),
        )
        if dd == "Original":
            for start in ("Lower ramp", "Upper ramp", "Right lane", "Left lane"):
                task = [
                    tuple(z["status"] == "success" for z in v)
                    for k, v in pairs.items()
                    if k[2] == start
                ]
                print(start, np.sum(task, axis=0), sum(all(x) for x in task))
    np.savez(HERE / "plotdata.npz", **data)


if __name__ == "__main__":
    main()
