"""Two held-out merges from the same frozen single-ramp End-to-End A2C.

From Highway: .venv/bin/python -B report/05_final_report/scripts/merge_sequences.py
"""

import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch

from figure_style import output_dir, page
from replay_art import save

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from highway_rl.rl.merging import config, evaluate
from highway_rl.simulation.vehicle import FRONT, REAR, WIDTH

SEED = 2
DECISIONS = config.N * config.STEPS["direct"] * config.UPDATES
STAGES = ("Initial state", "Speed adjustment", "Lane crossing", "Merge complete")
# The second frame shows the closest approach in (a) and active braking in (b).
CASES = ((1471, 9, "(a) Merging ahead"), (1131, 16, "(b) Merging behind"))
# 516 TeX points for IEEEtran's two columns. Camera windows use original video units.
W = 516 * 72 / 72.27
GUTTER, GAP = 73, 4
FRAME_W = (W - GUTTER - 3 * GAP) / 4
CROP_W, CROP_H = 616, 174  # 44 m at 14 pixels per metre
LEFT = (38, 71, 25, 9)  # column-wise pan to keep all visible cars uncut
SCALE = FRAME_W / CROP_W
FRAME_H = CROP_H * SCALE
H = 13 + 2 * (FRAME_H + 14) + 3


def replay(road, adjustment, ref):
    scene, i = evaluate.load_scenario(road)
    env, frames = evaluate.drive(scene, "direct", SEED, [i])
    trace = frames[i]
    ego, accel, rate, traffic = map(np.asarray, zip(*trace))
    x, y, psi, v, _ = ego.T
    end = float(env.entry[i])
    assert ref["split"] == "heldout" and int(ref["road"]) == road
    assert ref["status"] == config.STATUS[int(env.status[i])] == "success"
    assert (len(x) - 1) / 10 == float(ref["seconds"])
    np.testing.assert_allclose([end, x[-1], y[-1]],
                               [float(ref[k]) for k in ("ramp", "x", "y")],
                               atol=1e-6, rtol=0)
    # These trips do not reach the speed limits.
    np.testing.assert_allclose(np.diff(v), accel[1:] / 10, atol=1e-10)

    # TensorHighway appends new traffic to its queues. Never reselect the nearest car.
    slot = int(np.nanargmin(abs(traffic[0, 0] - x[0])))
    other = traffic[:, 0, slot]
    lead = x - other
    # Recover speeds using the simulator's trapezoidal longitudinal integration.
    ov = [float(scene[1][2, i, 0, slot])]
    for dx in np.diff(other):
        ov.append(20 * dx - ov[-1])
    assert min(ov) > 0 and max(ov) < 130 / 3.6
    np.testing.assert_allclose(ov[-1], env.v[i, 0, slot].item(), atol=1e-9, rtol=0)

    # Project the rotated footprint onto each axis. Positive clearance means
    # the cars are completely separated along the road, regardless of lane.
    c, s = np.cos(psi), np.sin(psi)
    rear = x + REAR * c - WIDTH * abs(s)
    front = x + FRONT * c + WIDTH * abs(s)
    ahead = rear - (other + FRONT)
    behind = other + REAR - front
    corners_y = y[:, None] + s[:, None] * [REAR, FRONT]
    inside = abs(corners_y).max(axis=1) + WIDTH * abs(c) <= 1.75
    success = inside & (abs(np.degrees(psi)) < 5)
    assert np.flatnonzero(success).tolist() == [len(trace) - 1]
    cross = int(np.flatnonzero(y >= -1.75)[0])
    ticks = (0, adjustment, cross, len(trace) - 1)
    assert all(a < b for a, b in zip(ticks, ticks[1:]))
    assert 0 < lead[0] < 3 and v[0] < ov[0]
    if road == 1471:
        assert np.argmin(lead) == adjustment and lead.min() > 0
        assert np.all(accel[1:cross + 1] > 0) and v[cross] > v[0]
        clearance = ahead
    else:
        level = int(np.flatnonzero(lead < 0)[0])
        assert level < adjustment and accel[level] < 0 and accel[adjustment] < 0
        assert v[cross] < v[adjustment] < v[0]
        clearance = behind
    clear = int(np.flatnonzero(clearance > 0)[0])
    assert clear < cross and np.all(clearance[clear:] > 0)
    print(f"Road {road}, right-lane slot {slot}, first clear {clear/10:.1f} s")
    stages = dict(zip(ticks, STAGES))
    rows = []
    for t in range(len(trace)):
        rows.append(dict(road=road, split=ref["split"], model="direct", seed=SEED,
                         decisions=DECISIONS, stage=stages.get(t, ""), time_s=t / 10,
                         ego_x_m=x[t], ego_y_m=y[t], ego_heading_deg=np.degrees(psi[t]),
                         ego_speed_m_s=v[t], ego_accel_preceding_step_m_s2=accel[t] if t else "",
                         right_lane_slot=slot, other_x_m=other[t], other_speed_m_s=ov[t],
                         ego_lead_m=lead[t], ego_rear_minus_other_front_m=ahead[t],
                         other_rear_minus_ego_front_m=behind[t], inside_right_lane=int(inside[t]),
                         status="success" if success[t] else "running"))
        if t in stages:
            print(f"  {t/10:.1f} s   {v[t]:.3f} m/s   lead {lead[t]:+.3f} m")
    return trace, end, ticks, rows


def plot(dest, records):
    fig = page(W, H, placed_width=516)
    def text(x, y, string, **kwargs):
        fig.text(x/W, 1-y/H, string, ha="center", va="center", **kwargs)

    for i, title in enumerate(STAGES):
        text(GUTTER+i*(FRAME_W+GAP)+FRAME_W/2, 5, title, weight="bold")
    all_rows, panels = [], []
    for row, (road, adjustment, name) in enumerate(CASES):
        trace, end, ticks, rows = replay(road, adjustment, records[road])
        all_rows.extend(rows)
        top = 13 + row * (FRAME_H + 17)
        text((GUTTER-5)/2, top+FRAME_H/2-5, name, weight="bold")
        text((GUTTER-5)/2, top+FRAME_H/2+5, f"Road {road}")
        for i, tick in enumerate(ticks):
            x = GUTTER + i*(FRAME_W+GAP)
            (ego_x, ego_y, psi, _, _), _, _, cars = trace[tick]
            x0 = ego_x + (LEFT[i] - 300) / 14
            span = CROP_W / 14
            assert x0 + span < end - 20  # taper is beyond these frames
            traffic = []
            for lane, queue in enumerate(cars):
                for j, u in enumerate(queue):
                    if not x0 - FRONT < u < x0 + span - REAR:
                        continue
                    tracked = lane == 0 and j == rows[tick]["right_lane_slot"]
                    paint = "steel" if tracked else ("white" if lane == 0 else "teal")
                    traffic.append((paint, u, 3.5 * lane, 0, tracked))
            assert sum(t[-1] for t in traffic) == 1
            traffic.append(("ego", ego_x, ego_y, psi, False))
            panels.append(((x, top, FRAME_W, FRAME_H), (x0, span, traffic)))
            speed = rows[tick]["ego_speed_m_s"]
            text(x+FRAME_W/2, top+FRAME_H+6.8,
                 rf"$t$ = {tick/10:.1f} s       $v$ = {speed:.1f} m/s")
    with (dest/"merge_sequences.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    save(fig, dest, "merge_sequences", panels, dpi=600)


if __name__ == "__main__":
    dest = output_dir().resolve()
    os.chdir(ROOT)
    torch.set_num_threads(1)
    assert DECISIONS == 10_000_000
    with (config.ROOT/"episodes.csv").open() as f:
        records = {int(r["road"]):r for r in csv.DictReader(f)
                   if r["model"] == "direct" and int(r["seed"]) == SEED and r["split"] == "heldout"}
    plot(dest, records)
