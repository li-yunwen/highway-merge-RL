"""Advance vehicles from explicit commands and record their motion."""

from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import combinations
from math import atan2, cos, hypot, sin

from highway_rl.simulation.dynamics import Control, State
from highway_rl.simulation.scene import Scene
from highway_rl.simulation.observation import Observation, ObservedVehicle


@dataclass(frozen=True)
class Frame:
    time: float
    states: tuple[State, ...]
    collision: bool
    offroad: bool


class Environment:
    """Each step takes one Control per vehicle, in scene order."""

    def __init__(self, scene: Scene, dt: float = 0.1):
        self.scene = scene
        self.dt = dt
        self.reset()

    def reset(self) -> Frame:
        self.vehicles = deepcopy(self.scene.vehicles)
        self.time = 0.0
        self.frames = [self.snapshot()]
        return self.frames[0]

    def step(self, controls: list[Control]) -> Frame:
        # Commands are supplied together, before any vehicle moves.
        for index, vehicle in enumerate(self.vehicles):
            vehicle.step(controls[index], self.dt)
        self.time += self.dt
        frame = self.snapshot()
        self.frames.append(frame)
        return frame

    def snapshot(self) -> Frame:
        footprints = [vehicle.footprint for vehicle in self.vehicles]
        return Frame(
            time=self.time,
            states=tuple(replace(vehicle.state) for vehicle in self.vehicles),
            collision=any(a.intersects(b) for a, b in combinations(footprints, 2)),
            offroad=any(not self.scene.road.covers(body) for body in footprints),
        )

    def observe(self, vehicle_index: int, radius: float = 60.0) -> Observation:
        """Observe nearby bodies; estimate velocity and turn rate from visible poses."""
        own = self.vehicles[vehicle_index]
        previous = self.frames[-2].states if len(self.frames) > 1 else None
        neighbors = []
        for index, vehicle in enumerate(self.vehicles):
            if index == vehicle_index:
                continue
            xmin, ymin, xmax, ymax = vehicle.geometry.outline_as_polygon.bounds
            offset = (xmin + xmax) / 2
            state = vehicle.state
            position = (state.x + offset * cos(state.psi), state.y + offset * sin(state.psi))
            if hypot(position[0] - own.state.x, position[1] - own.state.y) > radius:
                continue
            velocity = (state.vx * cos(state.psi), state.vx * sin(state.psi))
            yaw_rate = 0.0
            if previous is not None:
                old = previous[index]
                old_position = (old.x + offset * cos(old.psi), old.y + offset * sin(old.psi))
                old_own = previous[vehicle_index]
                if hypot(old_position[0] - old_own.x, old_position[1] - old_own.y) <= radius:
                    velocity = tuple((now - before) / self.dt for now, before in zip(position, old_position))
                    yaw_rate = atan2(sin(state.psi - old.psi), cos(state.psi - old.psi)) / self.dt
            neighbors.append(ObservedVehicle(
                index, position, velocity, state.psi, xmax - xmin, ymax - ymin, yaw_rate,
            ))
        return Observation(vehicle_index, replace(own, state=replace(own.state)), tuple(neighbors), radius)
