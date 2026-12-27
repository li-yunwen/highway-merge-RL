"""Shared terminal condition for the straight target lane in PD and A2C."""

from math import radians

from shapely.geometry import Polygon

from highway_rl.simulation.observation import Observation


class MergeGoal:
    def __init__(self, target_lane):
        self.lane = Polygon(target_lane)

    def reached(self, seen: Observation) -> bool:
        ego = seen.vehicle
        return abs(ego.state.psi) <= radians(5) and self.lane.covers(ego.footprint)
