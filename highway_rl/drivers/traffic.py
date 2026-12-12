"""IDM following, geometric passing conflicts, and pure-pursuit route tracking."""

from dataclasses import dataclass
from math import atan2, cos, hypot, inf, nextafter, sin, sqrt

from shapely.geometry import LineString, Point

from highway_rl.drivers.conflicts import acceleration_to_reach, arrival_time, predict_motion, route_conflicts
from highway_rl.simulation.dynamics import Control, Vehicle
from highway_rl.simulation.observation import Observation, ObservedVehicle


@dataclass(frozen=True)
class DriverParameters:
    desired_speed: float = 13.0  # m/s
    time_headway: float = 1.2  # s
    minimum_gap: float = 2.0  # m
    acceleration: float = 2.0  # m/s², free-road acceleration scale
    braking: float = 3.0  # m/s², comfortable braking scale
    yielding: float = 0.0  # dimensionless preference for passing after
    go_first: float = 0.0  # dimensionless preference for passing before
    prediction_horizon: float = 5.0  # s, measured-motion neighbor forecast


class TrafficDriver:
    def __init__(self, route: LineString, parameters: DriverParameters = DriverParameters()):
        self.route = route
        self.parameters = parameters

    def control(self, observation: Observation) -> Control:
        """Act on local observations, using only this driver's own planned route."""
        vehicle = observation.vehicle
        state = vehicle.state
        p = self.parameters
        following_penalty = 0.0
        conflicts = []

        for other in observation.neighbors:
            following = self.following(vehicle, other)
            if following is not None:
                gap, speed = following
                following_penalty = max(following_penalty, self._gap_penalty(state.vx, speed, gap))
            else:
                motion = predict_motion(other, p.prediction_horizon)
                _, _, regions = route_conflicts(
                    self.route, vehicle, motion, p.prediction_horizon, p.minimum_gap,
                )
                conflicts.extend((region, motion.speed, other.identifier) for region in regions)

        lower, physical_upper = vehicle.parameters.acc_limits
        baseline = p.acceleration * (1 - (state.vx / p.desired_speed) ** 4 - following_penalty)
        baseline = max(lower, min(physical_upper, baseline))
        # A passing preference cannot exceed the IDM command for an actual leader.
        upper = baseline if following_penalty > 0 else physical_upper
        acceleration = self._resolve_conflicts(vehicle, observation.identifier, baseline, lower, upper, conflicts)
        return Control(acceleration=acceleration, steering_rate=self._steering(vehicle))

    def following(self, vehicle: Vehicle, other: ObservedVehicle) -> tuple[float, float] | None:
        """An observed body aligned ahead on the own path is an IDM leader."""
        progress = self.route.project(Point(vehicle.state.x, vehicle.state.y))
        other_progress = self.route.project(Point(other.position))
        bounds = vehicle.geometry.outline_as_polygon.bounds
        corridor = self.route.buffer((bounds[3] - bounds[1]) / 2, cap_style=2, join_style=2)
        before = self.route.interpolate(max(0, other_progress - 0.5))
        after = self.route.interpolate(min(self.route.length, other_progress + 0.5))
        dx, dy = after.x - before.x, after.y - before.y
        length = hypot(dx, dy)
        tx, ty = dx / length, dy / length
        if (
            other_progress <= progress
            or not corridor.covers(other.centerline)
            or tx * cos(other.heading) + ty * sin(other.heading) <= 0
        ):
            return None
        rear_station = min(self.route.project(Point(xy)) for xy in other.footprint.exterior.coords)
        gap = rear_station - progress - bounds[2]
        speed = max(0.0, other.velocity[0] * tx + other.velocity[1] * ty)
        return gap, speed

    def _resolve_conflicts(self, vehicle, identifier, baseline, lower, upper, conflicts) -> float:
        """Intersect feasible before/after commands, then choose the preferred order."""
        speed = vehicle.state.vx
        speed_limit = vehicle.parameters.vx_limits[1]
        intervals = [(lower, upper)]
        active = {}
        for region, other_speed, other_index in conflicts:
            other_entry = arrival_time(region.other_entry, other_speed)
            other_exit = arrival_time(region.other_exit, other_speed)
            entry = arrival_time(region.entry, speed, baseline, speed_limit)
            exit = arrival_time(region.exit, speed, baseline, speed_limit)
            # Choose the feasible side of each boundary, including stop-at-entry.
            before = nextafter(acceleration_to_reach(region.exit, speed, other_entry, speed_limit), inf)
            if not (exit <= other_entry or other_exit <= entry):
                # Arrival order gives a common default; index breaks simultaneous arrivals.
                priority = (arrival_time(region.entry, speed), identifier) < (other_entry, other_index)
                active.setdefault(other_index, (before, priority))

            after = (
                nextafter(acceleration_to_reach(region.entry, speed, other_exit, speed_limit), -inf)
                if region.entry > 0 else -inf
            )
            # A stationary car outside the region does not reserve it indefinitely.
            if other_entry == inf:
                continue
            allowed = [(lower, min(upper, after)), (max(lower, before), upper)]
            intervals = [
                (max(a, c), min(b, d))
                for a, b in intervals for c, d in allowed
                if max(a, c) <= min(b, d)
            ]

        if not active:
            return baseline
        if not intervals:
            # If the clearance margin is already infeasible, braking can worsen a
            # cut-in from behind. Choose the command with least predicted overlap.
            def overlap(acceleration):
                worst = 0.0
                for region, other_speed, _ in conflicts:
                    entry = arrival_time(region.entry, speed, acceleration, speed_limit)
                    other_entry = arrival_time(region.other_entry, other_speed)
                    if entry == inf or other_entry == inf:
                        continue
                    exit = arrival_time(region.exit, speed, acceleration, speed_limit)
                    other_exit = arrival_time(region.other_exit, other_speed)
                    worst = max(worst, min(exit, other_exit) - max(entry, other_entry))
                return worst, abs(acceleration - baseline)

            return min((lower, baseline, upper), key=overlap)

        p = self.parameters

        def cost(acceleration):
            scale = p.acceleration if acceleration >= baseline else p.braking
            effort = ((acceleration - baseline) / scale) ** 2
            for before, priority in active.values():
                effort += (p.yielding + (not priority)) if acceleration >= before else (p.go_first + priority)
            return effort

        candidates = [max(a, min(b, baseline)) for a, b in intervals]
        return min(candidates, key=cost)

    def _gap_penalty(self, speed: float, leader_speed: float, gap: float) -> float:
        """IDM braking term, using bumper clearance and closing speed."""
        p = self.parameters
        closing_term = speed * (speed - leader_speed) / (2 * sqrt(p.acceleration * p.braking))
        desired_gap = p.minimum_gap + max(0.0, speed * p.time_headway + closing_term)
        return (desired_gap / max(gap, 0.1)) ** 2

    def _steering(self, vehicle: Vehicle) -> float:
        """Pure pursuit from the rear axle; the dynamics enforces actuator limits."""
        state = vehicle.state
        rear_x = state.x - vehicle.geometry.lr * cos(state.psi)
        rear_y = state.y - vehicle.geometry.lr * sin(state.psi)
        progress = self.route.project(Point(rear_x, rear_y))
        lookahead = max(6.0, 0.8 * state.vx)
        target = self.route.interpolate(progress + lookahead)
        dx, dy = target.x - rear_x, target.y - rear_y
        angle = atan2(dy, dx) - state.psi
        desired_angle = atan2(2 * vehicle.geometry.wheelbase * sin(angle), hypot(dx, dy))
        return 4.0 * (desired_angle - state.delta)
