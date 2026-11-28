"""Frozen-policy evaluation adapter for every configured original ex12 scene.

Original maps, geometries, player lists, and nominal starting states are read
directly. Steering follows connected lanelet paths in world coordinates. Only
the policy inputs are normalized to the road frame and mirrored for left merges.
Traffic remains the prototype's simplified IDM, without sensor occlusion.
"""

import copy
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import gymnasium as gym
import yaml
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from shapely.prepared import prep

from dg_commons.sim.scenarios import load_commonroad_scenario
from dg_commons.sim.scenarios.model_from_dyn_obstacle import infer_model_from_cr_dyn_obstacle

from highway_rl.env import ROOT, MergeEnv

SCENE_DIRECTORY = ROOT / "student-group-pdm4ar-2024hs-ex12-tailgaters-master/src/pdm4ar/exercises_def/ex12"


@dataclass(frozen=True)
class SceneSpec:
    key: str
    scenario: str
    level: int
    ego_index: int
    other_indices: tuple[int, ...]
    goal_lane: int
    max_time: float


def scene_specs():
    result = []
    for file in sorted(SCENE_DIRECTORY.glob("config_*.yaml")):
        config = yaml.safe_load(file.read_text())
        for index, case in enumerate(config["testcases"], start=1):
            result.append(SceneSpec(f"level{config['task_level']}_scene{index}", case["scenario"],
                                    config["task_level"], int(case["ego"]["original_name"][1:]),
                                    tuple(int(name[1:]) for name in case["others"]["names"]),
                                    case["ego"]["goal_lane_id"], float(case["max_sim_time"])))
    return result


def wrapped(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class LanePath:
    def __init__(self, points, lane_ids):
        self.points = np.asarray(points, dtype=float)
        self.line = LineString(self.points)
        self.lane_ids = tuple(lane_ids)

    def coordinates(self, xy):
        distance = self.line.project(Point(xy))
        point = np.asarray(self.line.interpolate(distance).coords[0])
        a = np.asarray(self.line.interpolate(max(0, distance - 0.3)).coords[0])
        b = np.asarray(self.line.interpolate(min(self.line.length, distance + 0.3)).coords[0])
        tangent = b - a
        tangent /= max(1e-12, np.linalg.norm(tangent))
        heading = math.atan2(tangent[1], tangent[0])
        lateral = float(np.dot(np.asarray(xy) - point, [-tangent[1], tangent[0]]))
        return distance, lateral, heading


def connected_path(network, lane_id):
    """Extend a lanelet through its straightest predecessors and successors."""
    center = network.find_lanelet_by_id(lane_id)
    ids = [lane_id]
    visited = {lane_id}
    before, after = [], []

    def choose(current, candidates, backwards):
        current_points = current.center_vertices
        current_direction = current_points[1] - current_points[0] if backwards else current_points[-1] - current_points[-2]
        current_heading = math.atan2(current_direction[1], current_direction[0])
        def score(candidate):
            points = network.find_lanelet_by_id(candidate).center_vertices
            vector = points[-1] - points[-2] if backwards else points[1] - points[0]
            return abs(wrapped(math.atan2(vector[1], vector[0]) - current_heading))
        return network.find_lanelet_by_id(min(candidates, key=score))

    current = center
    while available := [i for i in current.predecessor if i not in visited]:
        current = choose(current, available, True)
        before.insert(0, current)
        ids.insert(0, current.lanelet_id)
        visited.add(current.lanelet_id)
    current = center
    while available := [i for i in current.successor if i not in visited]:
        current = choose(current, available, False)
        after.append(current)
        ids.append(current.lanelet_id)
        visited.add(current.lanelet_id)
    points = []
    for lane in before + [center] + after:
        for point in lane.center_vertices:
            if not points or np.linalg.norm(point - points[-1]) > 1e-6:
                points.append(point)
    return LanePath(points, ids)


@lru_cache(maxsize=8)
def scene_assets(spec):
    scenario, _ = load_commonroad_scenario(spec.scenario, str(SCENE_DIRECTORY))
    network = scenario.lanelet_network
    indices = (spec.ego_index,) + spec.other_indices
    models = [infer_model_from_cr_dyn_obstacle(scenario.dynamic_obstacles[i], color="blue") for i in indices]
    paths = []
    for model in models:
        state = model.get_state()
        lane_ids = network.find_lanelet_by_position([np.array([state.x, state.y])])[0]
        if not lane_ids:
            raise ValueError(f"{spec.key}: initial player is outside lanelets")
        def direction_error(lane_id):
            path = connected_path(network, lane_id)
            return abs(wrapped(state.psi - path.coordinates([state.x, state.y])[2]))
        paths.append(connected_path(network, min(lane_ids, key=direction_error)))
    goal = connected_path(network, spec.goal_lane)
    road = unary_union([Polygon(np.vstack((lane.left_vertices, lane.right_vertices[::-1]))) for lane in network.lanelets])
    lane_polygons = [{"id": lane.lanelet_id,
                      "polygon": np.vstack((lane.left_vertices, lane.right_vertices[::-1])).tolist()}
                     for lane in network.lanelets]
    return models, paths, goal, road, lane_polygons


class SceneEnv(MergeEnv):
    """The prototype action semantics with world-coordinate lane following."""

    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.templates, self.paths, self.goal_path, self.road, self.lane_polygons = scene_assets(spec)
        # Dataset lane polygons have sub-millimeter seams at shared boundaries.
        # Heal only that numerical tolerance, without changing rendered geometry.
        self.prepared_road = prep(self.road.buffer(0.001))

    def reset(self, *, seed=None, options=None):
        # Do not call MergeEnv.reset: preserve the actual scene's vehicle states.
        gym.Env.reset(self, seed=seed)
        perturb = bool((options or {}).get("perturb", False))
        self.time = 0.0
        self.committed = False
        self.stable_steps = 0
        self.last_action = 1
        self.outcome = "running"
        self.min_clearance = 100.0
        self.original = not perturb
        accepted = False
        for attempt in range(100 if perturb else 1):
            self.models = copy.deepcopy(self.templates)
            self.desired_speeds = np.array([max(0.5, model.get_state().vx) for model in self.models])
            if perturb:
                for i, model in enumerate(self.models):
                    state = model.get_state()
                    along, _, _ = self.paths[i].coordinates([state.x, state.y])
                    # Keep original lateral placement; perturb longitudinally.
                    shift = float(self.np_random.uniform(-2, 2))
                    a = np.asarray(self.paths[i].line.interpolate(along).coords[0])
                    b = np.asarray(self.paths[i].line.interpolate(np.clip(along + shift, 0, self.paths[i].line.length)).coords[0])
                    state.x += float(b[0] - a[0])
                    state.y += float(b[1] - a[1])
                    state.vx *= float(self.np_random.uniform(0.9, 1.1))
                    model.set_state(state)
                    self.desired_speeds[i] = max(0.5, state.vx)
            footprint = self.models[0].get_footprint()
            self.initial_valid = (self.prepared_road.covers(footprint)
                                  and not any(footprint.intersects(model.get_footprint()) for model in self.models[1:]))
            if self.initial_valid:
                accepted = True
                break
        if not accepted:
            raise ValueError(f"{self.spec.key}: invalid initial ego placement")
        self.reset_attempts = attempt + 1
        self._model_indices = {id(model): i for i, model in enumerate(self.models)}
        ego = self.models[0].get_state()
        _, lateral, _ = self.goal_path.coordinates([ego.x, ego.y])
        self.mirror = 1.0 if lateral >= 0 else -1.0
        # Fixed identity slots emulate training. All other players remain active
        # physically but cannot be added to the already-trained 14-input network.
        ego_along = self.goal_path.coordinates([ego.x, ego.y])[0]
        candidates = []
        for i, model in enumerate(self.models[1:], start=1):
            state = model.get_state()
            along, lateral, _ = self.goal_path.coordinates([state.x, state.y])
            if abs(lateral) < 2.0:
                candidates.append((along - ego_along, i))
        front = sorted((d, i) for d, i in candidates if d >= 0)
        rear = sorted(((d, i) for d, i in candidates if d < 0), reverse=True)
        if rear:
            self.slots = [rear[0][1], front[0][1] if front else None]
        else:
            self.slots = [front[j][1] if j < len(front) else None for j in range(2)]
        self.previous_error = self.lateral_error()
        return self._obs(), self._info()

    def _time_limit(self):
        return self.spec.max_time

    def lateral_error(self):
        state = self.models[0].get_state()
        return abs(self.goal_path.coordinates([state.x, state.y])[1])

    def _heading_error(self):
        state = self.models[0].get_state()
        heading = self.goal_path.coordinates([state.x, state.y])[2]
        return wrapped(state.psi - heading)

    def _obs(self):
        ego = self.models[0].get_state()
        _, lateral, heading = self.goal_path.coordinates([ego.x, ego.y])
        tangent = np.array([math.cos(heading), math.sin(heading)])
        normal = np.array([-tangent[1], tangent[0]]) * self.mirror
        values = [lateral * self.mirror / 3.5, self._heading_error() * self.mirror * 5,
                  ego.vx / 15, ego.delta * self.mirror * 5, float(self.committed), self.time / 8]
        for slot in self.slots:
            if slot is None:
                values.extend([0, 0, 0, 0])
                continue
            state = self.models[slot].get_state()
            relative = np.array([state.x - ego.x, state.y - ego.y])
            along = float(relative @ tangent)
            values.extend([along / 40, float(relative @ normal) / 3.5, (state.vx - ego.vx) / 10, 1]
                          if abs(along) <= 40 else [0, 0, 0, 0])
        return np.clip(np.asarray(values, dtype=np.float32), -5, 5)

    def _steering(self, model, lane):
        index = self._model_indices[id(model)]
        path = self.goal_path if index == 0 and self.committed else self.paths[index]
        state = model.get_state()
        along, _, _ = path.coordinates([state.x, state.y])
        lookahead = max(7.0, state.vx * 0.8)
        target = path.line.interpolate(min(path.line.length, along + lookahead))
        angle = wrapped(math.atan2(target.y - state.y, target.x - state.x) - state.psi)
        distance = max(1.0, math.hypot(target.x - state.x, target.y - state.y))
        desired_delta = math.atan2(2 * model.model_geometry.wheelbase * math.sin(angle), distance)
        return float(np.clip(4 * (desired_delta - state.delta), -0.5, 0.5))

    def _traffic_acc(self, index):
        state = self.models[index].get_state()
        _, _, heading = self.paths[index].coordinates([state.x, state.y])
        tangent = np.array([math.cos(heading), math.sin(heading)])
        normal = np.array([-tangent[1], tangent[0]])
        interaction = 0.0
        for j, model in enumerate(self.models):
            if j == index:
                continue
            other = model.get_state()
            relative = np.array([other.x - state.x, other.y - state.y])
            forward = float(relative @ tangent)
            if forward > 0 and abs(float(relative @ normal)) < 2.2:
                gap = max(0.5, forward - 5)
                desired_gap = 2 + max(0.0, 0.8 * state.vx + state.vx * (state.vx - other.vx) / (2 * math.sqrt(6)))
                interaction = max(interaction, (desired_gap / gap) ** 2)
        return float(np.clip(2 * (1 - (state.vx / self.desired_speeds[index]) ** 4 - interaction), -6, 2))

    def scene_metadata(self):
        return {"key": self.spec.key, "scenario": self.spec.scenario, "level": self.spec.level,
                "goal_lane": self.spec.goal_lane, "goal_path_lanelets": self.goal_path.lane_ids,
                "max_time": self.spec.max_time, "traffic_count": len(self.spec.other_indices),
                "player_indices": [self.spec.ego_index, *self.spec.other_indices],
                "mirrored_policy_inputs": self.mirror < 0, "policy_slots": self.slots,
                "goal_centerline": self.goal_path.points.tolist(),
                "lane_polygons": self.lane_polygons,
                "footprints": [list(model.model_geometry.outline_as_polygon.exterior.coords) for model in self.models]}
