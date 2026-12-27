"""Choose a gap on a straight highway, then track the lane change with PD feedback."""

from dataclasses import dataclass
from math import atan2, cos, sin

import numpy as np
from shapely.geometry import LineString, Point

from highway_rl.drivers.following import following_gap
from highway_rl.simulation.dynamics import Control
from highway_rl.simulation.observation import Observation
from highway_rl.simulation.scenarios import change_path


@dataclass(frozen=True)
class PDParameters:
    desired_speed: float = 10.0  # m/s
    speed_p: float = 0.8  # 1/s
    gap_p: float = 0.3  # 1/s²
    gap_d: float = 0.8  # 1/s
    time_headway: float = 1.4  # s
    minimum_gap: float = 2.0  # m
    lookahead: float = 8.0  # m
    heading_p: float = 0.8
    heading_d: float = 0.15  # s
    steering_rate_gain: float = 4.0  # 1/s


class PDTracker:
    """Track a requested acceleration and commit to a lane change on request."""
    def __init__(self, source: LineString, target: LineString, opening_x: float,
                 parameters: PDParameters = PDParameters(), dt: float = 0.1):
        self.opening_x = opening_x
        self.source = source
        self.target = target
        self.route = source
        self.start_x = None
        self.parameters = parameters
        self.dt = dt
        self.previous_heading_error = None

    def initiate(self, state):
        if self.start_x is None and state.x >= self.opening_x:
            self.start_x = state.x
            self.route = change_path(self.source, self.target, state.x, max(18.0, 3 * state.vx))
            self.previous_heading_error = None

    def track(self, vehicle, acceleration: float) -> Control:
        state, p = vehicle.state, self.parameters
        rear_x = state.x - vehicle.geometry.lr * cos(state.psi)
        rear_y = state.y - vehicle.geometry.lr * sin(state.psi)
        station = self.route.project(Point(rear_x, rear_y))
        target = self.route.interpolate(station + p.lookahead)
        target_heading = atan2(target.y - rear_y, target.x - rear_x)
        heading_error = atan2(sin(target_heading - state.psi), cos(target_heading - state.psi))
        error_rate = 0.0 if self.previous_heading_error is None else (heading_error - self.previous_heading_error) / self.dt
        self.previous_heading_error = heading_error
        desired_steering = p.heading_p * heading_error + p.heading_d * error_rate
        steering_rate = p.steering_rate_gain * (desired_steering - state.delta)
        return Control(
            acceleration=float(np.clip(acceleration, *vehicle.parameters.acc_limits)),
            steering_rate=float(np.clip(steering_rate, -vehicle.parameters.ddelta_max, vehicle.parameters.ddelta_max)),
        )


class PDDriver(PDTracker):
    def _gap_open(self, vehicle, adjacent, distance: float) -> bool:
        """Require front and rear clearance throughout a constant-speed forecast."""
        state, p = vehicle.state, self.parameters
        rear, _, front, _ = vehicle.bounds
        duration = distance / max(state.vx, 1.0)
        self.forecast = {}
        for other in adjacent:
            # Under constant speeds the smallest signed gap is at one endpoint.
            dx = other.position[0] - state.x
            closing = state.vx - other.velocity[0]
            gap = dx - front if dx >= 0 else -dx + rear
            loss = max(0, closing if dx >= 0 else -closing) * duration
            side = "front" if dx >= 0 else "rear"
            clearance = gap - other.length / 2 - loss
            if side not in self.forecast or clearance < self.forecast[side][0]:
                self.forecast[side] = (clearance, other.identifier)
        return all(gap >= p.minimum_gap for gap, _ in self.forecast.values())

    def control(self, observation: Observation) -> Control:
        vehicle = observation.vehicle
        state, p = vehicle.state, self.parameters
        speed = p.desired_speed
        adjacent = [o for o in observation.neighbors
                    if abs(o.position[1] - self.target.coords[0][1]) <= o.width / 2]
        self.reference = ("Cruise", None)
        self.forecast = None
        if self.start_x is None:
            length = max(18.0, 3 * state.vx)
            if self._gap_open(vehicle, adjacent, length):
                self.initiate(state)
            else:
                # Match the nearest car once there is room behind it.
                nearest = min(adjacent, key=lambda o: abs(o.position[0] - state.x))
                dx = nearest.position[0] - state.x
                spacing = vehicle.bounds[2] + nearest.length / 2 + p.minimum_gap
                lag = min(2.0, max(0, spacing - dx) / 2)
                remaining = self.source.coords[-1][0] - state.x - 18
                matching = nearest.velocity[0] - lag
                if matching < speed:
                    speed = matching
                    self.reference = ("Speed reference", nearest.identifier)
                if remaining / 2 < speed:
                    speed = remaining / 2
                    self.reference = ("Lane end", None)
                speed = max(0, speed)

        acceleration = p.speed_p * (speed - state.vx)
        # Keep following the original leader until Ego clears the source lane.
        for lane in (self.source, self.target):
            if lane is self.target and self.start_x is None:
                continue
            if lane is self.source and abs(state.y - lane.coords[0][1]) > vehicle.geometry.width:
                continue
            for other in observation.neighbors:
                following = following_gap(lane, vehicle, other)
                if following is not None:
                    gap, leader_speed = following
                    desired_gap = p.minimum_gap + p.time_headway * state.vx
                    command = p.gap_p * (gap - desired_gap) + p.gap_d * (leader_speed - state.vx)
                    if command < acceleration:
                        acceleration = command
                        self.reference = ("Following", other.identifier)

        return self.track(vehicle, acceleration)
