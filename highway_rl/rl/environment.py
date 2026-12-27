"""One policy decision spans five 0.1 s bicycle simulation steps."""

import gymnasium as gym
import numpy as np

from highway_rl.rl.actions import IncrementalTracker, apply_action
from highway_rl.rl.features import FEATURES, features
from highway_rl.rl.safety import clearance_risk
from highway_rl.simulation.merge import MergeGoal
from highway_rl.simulation.env import Environment
from highway_rl.simulation.scenarios import build_scene, build_traffic


class MergeEnv(gym.Env):
    def __init__(self, sample, history=False):
        self.action_space = gym.spaces.Discrete(9)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (4 * FEATURES,), dtype=np.float32)
        self.history = history
        self.sample = sample

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        scenario = options["scenario"] if options else self.sample(self.np_random)
        scene = build_scene(scenario)
        self.sim = Environment(scene)
        self.tracker = IncrementalTracker(*scene.routes, scenario.opening_x, dt=self.sim.dt)
        self.traffic = build_traffic(scene, scenario)
        self.goal = MergeGoal(scene.lane_polygons[1])
        self.limit = round(scenario.time_limit / self.sim.dt)
        self.start_time = self.first_allowed = None
        self.safety_costs = [0.]  # one entry per simulation frame
        self.retreats = self.pauses = 0
        first = features(self.sim.observe(0), self.tracker)
        self.window = [first] * 4
        return np.concatenate(self.window), {}

    def step(self, action):
        ego = self.sim.vehicles[0]
        reward = 0.0
        status = None
        if self.first_allowed is None and ego.state.x >= self.tracker.opening_x:
            self.first_allowed = self.sim.time
        previous = self.tracker.offset
        requested = apply_action(self.tracker, ego, action)
        offset = self.tracker.offset
        if self.start_time is None and offset > 0:
            self.start_time = self.sim.time
        self.retreats += int(offset < previous)
        self.pauses += int(0 < offset == previous < 3.5)
        for _ in range(5):
            control = self.tracker.track(ego, requested)
            traffic = [driver.control(self.sim.observe(i)) for i, driver in enumerate(self.traffic, 1)]
            last_x, last_y = ego.state.x, ego.state.y
            frame = self.sim.step([control, *traffic])
            reward -= 0.01 + 0.002 * control.acceleration**2
            reward += 0.005 * (ego.state.x - last_x)
            reward += abs(last_y) - abs(ego.state.y)
            seen = self.sim.observe(0)
            cost = 2.0 * self.sim.dt * clearance_risk(seen)
            reward -= cost
            self.safety_costs.append(cost)
            if frame.collision or frame.offroad:
                status = "collision" if frame.collision else "offroad"
                reward -= 10
                break
            reward -= 0.006 * abs(ego.state.vx - 9)
            if self.goal.reached(seen):
                status = "success"
                reward += 10
                break
            if len(self.sim.frames) - 1 >= self.limit:
                status = "timeout"
                reward -= 5
                break
        info = {}
        if status:
            info = dict(status=status, elapsed=round(frame.time, 1), start_time=None, delay=None)
            info.update(merge_time=info["elapsed"] if status == "success" else None,
                        completion_time=info["elapsed"] if status == "success" else None)
            info["safety_cost"] = round(sum(self.safety_costs), 4)
            info.update(retreats=self.retreats, pauses=self.pauses)
            if self.start_time is not None:
                info.update(start_time=round(self.start_time, 1),
                            delay=round(self.start_time - self.first_allowed, 1))
        obs = features(self.sim.observe(0), self.tracker)
        # Repeating the current frame keeps network size identical in both arms.
        self.window = self.window[1:] + [obs] if self.history else [obs] * 4
        return np.concatenate(self.window), reward, status in ("success", "collision", "offroad"), status == "timeout", info
