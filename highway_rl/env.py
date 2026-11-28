"""Small ex12-derived merge task using the original map and dg-commons dynamics.

The policy selects a merge commitment and longitudinal acceleration. A geometric
pure-pursuit tracker handles steering. Background traffic uses a simple IDM law.
This intentionally does not implement the full original simulator or occlusion.
"""

import copy
import math
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.prepared import prep

from dg_commons.sim.models.vehicle import VehicleCommands
from dg_commons.sim.scenarios import load_commonroad_scenario
from dg_commons.sim.scenarios.model_from_dyn_obstacle import infer_model_from_cr_dyn_obstacle

ROOT = Path(__file__).resolve().parents[1]
ACTION_NAMES = ("wait / brake", "wait / coast", "wait / accelerate", "merge / brake", "merge / coast", "merge / accelerate")


@lru_cache(maxsize=1)
def load_assets():
    directory = ROOT / "student-group-pdm4ar-2024hs-ex12-tailgaters-master/src/pdm4ar/exercises_def/ex12"
    scenario, _ = load_commonroad_scenario("ZAM_Zip-1_64_T-1", str(directory))
    lanes = [scenario.lanelet_network.find_lanelet_by_id(i) for i in (25, 26)]
    road = unary_union([Polygon(np.vstack((lane.left_vertices, lane.right_vertices[::-1]))) for lane in lanes])
    models = [infer_model_from_cr_dyn_obstacle(obstacle, color="blue") for obstacle in scenario.dynamic_obstacles]
    return lanes, road, models


class MergeEnv(gym.Env):
    """Six actions, 14 state features, a 0.2 s decision period, and an 8 s limit."""

    metadata = {"render_modes": []}
    dt = 0.1
    decision_dt = 0.2

    def __init__(self, two_ahead_probability=0.35):
        super().__init__()
        self.two_ahead_probability = two_ahead_probability
        self.lanes, self.road, self.templates = load_assets()
        self.prepared_road = prep(self.road)
        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Box(-5.0, 5.0, (14,), np.float32)

    def lane_y(self, x, lane):
        points = self.lanes[lane].center_vertices
        return float(np.interp(x, points[:, 0], points[:, 1]))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.models = copy.deepcopy(self.templates)
        self.time = 0.0
        self.committed = False
        self.stable_steps = 0
        self.last_action = 1
        self.outcome = "running"
        self.min_clearance = 100.0
        self.original = bool(options.get("original", False))
        if self.original:
            self.desired_speeds = np.array([12.0, 11.23, 11.23])
        else:
            ego = self.models[0].get_state()
            ego.x = float(self.np_random.uniform(-130, -115))
            ego.y = self.lane_y(ego.x, 0)
            ego.psi = 0.0
            ego.vx = float(self.np_random.uniform(10, 13))
            self.models[0].set_state(ego)
            self.desired_speeds = np.array([12.0, self.np_random.uniform(11, 15), self.np_random.uniform(11, 15)])
            # Include both the original two-ahead configuration and the harder
            # rear/front configuration where an immediate merge can collide.
            if self.two_ahead_probability > 0 and self.np_random.random() < self.two_ahead_probability:
                near = self.np_random.uniform(10, 22)
                offsets = [near, near + self.np_random.uniform(13, 24)]
            else:
                offsets = [self.np_random.uniform(-22, 2), self.np_random.uniform(16, 38)]
            for i, offset in enumerate(offsets, start=1):
                state = self.models[i].get_state()
                state.x = float(ego.x + offset)
                state.y = self.lane_y(state.x, 1)
                state.psi = 0.0
                state.delta = 0.0
                state.vx = float(self.desired_speeds[i])
                self.models[i].set_state(state)
        self.previous_error = self.lateral_error()
        return self._obs(), self._info()

    def lateral_error(self):
        ego = self.models[0].get_state()
        return abs(ego.y - self.lane_y(ego.x, 1))

    def _heading_error(self):
        return self.models[0].get_state().psi

    def _time_limit(self):
        return 8.0

    def _obs(self):
        ego = self.models[0].get_state()
        values = [(ego.y - self.lane_y(ego.x, 1)) / 3.5, ego.psi * 5, ego.vx / 15,
                  ego.delta * 5, float(self.committed), self.time / 8]
        # Fixed identity slots; state observations are range-limited, no occlusion.
        for model in self.models[1:]:
            state = model.get_state()
            visible = abs(state.x - ego.x) <= 40
            values.extend([(state.x - ego.x) / 40, (state.y - ego.y) / 3.5,
                           (state.vx - ego.vx) / 10, 1.0] if visible else [0, 0, 0, 0])
        return np.clip(np.asarray(values, dtype=np.float32), -5, 5)

    def _steering(self, model, lane):
        state = model.get_state()
        lookahead = max(7.0, state.vx * 0.8)
        target_y = self.lane_y(state.x + lookahead, lane)
        angle = math.atan2(target_y - state.y, lookahead) - state.psi
        desired_delta = math.atan2(2 * model.model_geometry.wheelbase * math.sin(angle), lookahead)
        return float(np.clip(4 * (desired_delta - state.delta), -0.5, 0.5))

    def _traffic_acc(self, index):
        state = self.models[index].get_state()
        desired = self.desired_speeds[index]
        interaction = 0.0
        for j, other in enumerate(self.models):
            if j == index:
                continue
            lead = other.get_state()
            # React to ego as it enters the lane. No access to the RL action.
            if lead.x > state.x and abs(lead.y - state.y) < 2.2:
                gap = max(0.5, lead.x - state.x - 5.0)
                closing = state.vx - lead.vx
                desired_gap = 2.0 + max(0.0, 0.8 * state.vx + state.vx * closing / (2 * math.sqrt(2 * 3)))
                interaction = max(interaction, (desired_gap / gap) ** 2)
        return float(np.clip(2 * (1 - (state.vx / desired) ** 4 - interaction), -6, 2))

    def step(self, action):
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        self.last_action = action
        self.committed = self.committed or action >= 3
        acceleration = (-3.0, 0.0, 2.0)[action % 3]
        collision = offroad = False
        for _ in range(2):
            ego = self.models[0].get_state()
            acc = acceleration if 3 < ego.vx < 18 else float(np.clip(12 - ego.vx, -3, 2))
            commands = [VehicleCommands(acc=acc, ddelta=self._steering(self.models[0], int(self.committed)))]
            commands += [VehicleCommands(acc=self._traffic_acc(i), ddelta=self._steering(model, 1))
                         for i, model in enumerate(self.models[1:], start=1)]
            for model, command in zip(self.models, commands):
                model.update(command, Decimal("0.1"))
            self.time = round(self.time + self.dt, 8)
            footprint = self.models[0].get_footprint()
            offroad = not self.prepared_road.covers(footprint)
            for other in self.models[1:]:
                shape = other.get_footprint()
                collision |= footprint.intersects(shape)
                self.min_clearance = min(self.min_clearance, footprint.distance(shape))
            if collision or offroad:
                break
        error = self.lateral_error()
        ego = self.models[0].get_state()
        self.stable_steps = self.stable_steps + 1 if error < 0.4 and abs(self._heading_error()) < 0.08 else 0
        success = self.stable_steps >= 5 and not collision and not offroad
        terminated = bool(collision or offroad or success)
        truncated = self.time >= self._time_limit() and not terminated
        reward = 3 * (self.previous_error - error) - 0.18 - 0.05 * error - 0.01 * abs(acceleration)
        reward -= 0.01 * abs(ego.vx - 12)
        if collision or offroad:
            reward -= 80
        elif success:
            reward += 80
        elif truncated:
            reward -= 20
        self.previous_error = error
        self.outcome = "collision" if collision else "offroad" if offroad else "success" if success else "timeout" if truncated else "running"
        return self._obs(), float(reward), terminated, truncated, self._info()

    def _info(self):
        return {"outcome": self.outcome, "time": self.time, "lateral_error": self.lateral_error(),
                "min_clearance": self.min_clearance, "committed": self.committed}

    def snapshot(self):
        return {"time": self.time, "states": [[float(s.x), float(s.y), float(s.psi), float(s.vx)]
                 for s in (m.get_state() for m in self.models)], "action": self.last_action,
                "committed": self.committed, "outcome": self.outcome}
