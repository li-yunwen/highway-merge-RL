"""Kinematic bicycle dynamics, with position measured at the center of gravity.

State: (x, y, psi, vx, delta), using meters, seconds, and radians.
vx is velocity along the car body. Inputs are acceleration and steering rate.
Vehicle dimensions and actuator limits come from the loaded scene.
"""

from dataclasses import dataclass
from functools import cached_property
from math import cos, sin, tan

import numpy as np
from scipy.integrate import solve_ivp
from shapely.geometry import Polygon

from dg_commons.sim.models.vehicle import VehicleState as State
from dg_commons.sim.models.vehicle_structures import VehicleGeometry
from dg_commons.sim.models.vehicle_utils import VehicleParameters


@dataclass(frozen=True)
class Control:
    acceleration: float = 0.0  # m/s²
    steering_rate: float = 0.0  # rad/s


@dataclass
class Vehicle:
    state: State
    geometry: VehicleGeometry
    parameters: VehicleParameters

    @cached_property
    def bounds(self):
        return self.geometry.outline_as_polygon.bounds

    def derivative(self, s: np.ndarray, control: Control) -> list[float]:
        """Return (dx/dt, dy/dt, dpsi/dt, dvx/dt, ddelta/dt)."""
        _, _, psi, vx, delta = s
        p = self.parameters
        acceleration = np.clip(control.acceleration, *p.acc_limits)
        steering_rate = np.clip(control.steering_rate, -p.ddelta_max, p.ddelta_max)

        # At a physical limit, only commands pointing back inside are allowed.
        if (vx <= p.vx_limits[0] and acceleration < 0) or (vx >= p.vx_limits[1] and acceleration > 0):
            acceleration = 0.0
        if (delta <= -p.delta_max and steering_rate < 0) or (delta >= p.delta_max and steering_rate > 0):
            steering_rate = 0.0

        yaw_rate = vx * tan(delta) / self.geometry.wheelbase
        vy = self.geometry.lr * yaw_rate
        return [
            vx * cos(psi) - vy * sin(psi),
            vx * sin(psi) + vy * cos(psi),
            yaw_rate,
            acceleration,
            steering_rate,
        ]

    def step(self, control: Control, dt: float) -> None:
        """Integrate one time interval with a constant control command."""
        state, p = self.state, self.parameters
        if state.delta == 0 and control.steering_rate == 0:
            # Integrate the straight segment exactly, including a speed limit hit.
            a = min(max(control.acceleration, p.acc_limits[0]), p.acc_limits[1])
            v = min(max(state.vx + a * dt, p.vx_limits[0]), p.vx_limits[1])
            accelerating_time = (v - state.vx) / a if a else dt
            distance = v * dt + (state.vx - v) * accelerating_time / 2
            self.state = State(x=state.x + distance * cos(state.psi), y=state.y + distance * sin(state.psi),
                               psi=state.psi, vx=v, delta=0)
            return
        solution = solve_ivp(
            lambda time, s: self.derivative(s, control),
            (0.0, dt), self.state.as_ndarray(), rtol=1e-7, atol=1e-9,
        )
        s = solution.y[:, -1]
        s[3] = np.clip(s[3], *self.parameters.vx_limits)
        s[4] = np.clip(s[4], -self.parameters.delta_max, self.parameters.delta_max)
        self.state = State.from_array(s)

    @property
    def footprint(self) -> Polygon:
        """Car body in world coordinates, for collision checks and drawing."""
        s = self.state
        c, sn = cos(s.psi), sin(s.psi)
        return Polygon([(s.x + c*x - sn*y, s.y + sn*x + c*y) for x, y in self.geometry.outline])
