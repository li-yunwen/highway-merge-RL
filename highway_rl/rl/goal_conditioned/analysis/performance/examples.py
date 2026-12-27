"""Select and replay matched evaluation examples for reports and video galleries."""

import csv
from collections import Counter

import numpy as np

from ...config import DENSE, STARTS, TOTAL_M
from ...replay import load_scenario, replay as replay_trip


def capture(row, policy, traffic):
    scenario = load_scenario(int(row["road"]), traffic, row["origin"], row["target"])
    assert scenario.goal_x == float(row["goal_x"])
    return replay_trip(scenario, policy=policy, million=TOTAL_M)


def read_crossing(million):
    with (DENSE / f"crossing_{million}m.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("checkpoint", "road"):
            row[key] = int(row[key])
        for key in ("goal_x", "seconds", "y", "slew"):
            row[key] = float(row[key])
    return rows


def paired_examples(rows):
    # Prefer paired successes near median time. Otherwise show the commonest outcome pair.
    for i in range(len(STARTS)):
        pairs = list(zip(rows[2*i::8],rows[2*i+1::8]))
        counts = Counter((a['status'],b['status']) for a,b in pairs)
        key = ('success','success') if counts['success','success'] else counts.most_common(1)[0][0]
        eligible = [(a,b) for a,b in pairs if (a['status'],b['status']) == key]
        median = np.median([a['seconds']+b['seconds'] for a,b in eligible])
        a,b = min(eligible,key=lambda p: abs(p[0]['seconds']+p[1]['seconds']-median))
        pair = [(row, capture(row, "dense", "dense")) for row in (a, b)]
        for row, trip in pair:
            assert trip.status == row["status"] and trip.seconds == row["seconds"]
            assert trip.states[-1, 1] == row["y"]
        yield pair
