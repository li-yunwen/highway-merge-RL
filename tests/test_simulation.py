"""Small checks for the new physics loop."""

from dataclasses import replace
from decimal import Decimal
import unittest

import numpy as np
from dg_commons.sim.models.vehicle import VehicleCommands, VehicleModel

from highway_rl.simulation.dynamics import Control, State, Vehicle
from highway_rl.simulation.env import Environment
from highway_rl.simulation.scene import load_scene


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.reference = VehicleModel.default_car(State(x=0, y=0, psi=0, vx=10, delta=0))
        self.vehicle = Vehicle(
            replace(self.reference.get_state()), self.reference.model_geometry, self.reference.vp,
        )

    def test_straight_motion_matches_constant_acceleration(self):
        for _ in range(10):
            self.vehicle.step(Control(acceleration=2), 0.1)
        np.testing.assert_allclose(self.vehicle.state.as_ndarray(), [11, 0, 0, 12, 0], atol=1e-8)

    def test_turn_matches_existing_simulator(self):
        initial = State(x=0, y=0, psi=0.2, vx=8, delta=0.08)
        self.vehicle.state = replace(initial)
        self.reference.set_state(replace(initial))
        for _ in range(10):
            self.vehicle.step(Control(acceleration=0.5, steering_rate=0.02), 0.1)
            self.reference.update(VehicleCommands(acc=0.5, ddelta=0.02), Decimal("0.1"))
        np.testing.assert_allclose(
            self.vehicle.state.as_ndarray(), self.reference.get_state().as_ndarray(), atol=1e-5,
        )

    def test_speed_and_steering_stay_within_physical_limits(self):
        p = self.vehicle.parameters
        self.vehicle.state = State(x=0, y=0, psi=0, vx=p.vx_limits[1] - 0.1, delta=p.delta_max - 0.01)
        self.vehicle.step(Control(acceleration=100, steering_rate=100), 0.2)
        self.assertAlmostEqual(self.vehicle.state.vx, p.vx_limits[1], places=4)
        self.assertAlmostEqual(self.vehicle.state.delta, p.delta_max, places=4)

    def test_environment_records_independent_frames_and_resets(self):
        scene = load_scene((0, 1))
        env = Environment(scene)
        initial_x = env.frames[0].states[0].x
        frame = env.step([Control(acceleration=1), Control()])
        self.assertGreater(frame.states[0].x, initial_x)
        self.assertEqual(env.frames[0].states[0].x, initial_x)
        self.assertEqual(scene.vehicles[0].state.x, initial_x)
        env.reset()
        self.assertEqual(env.vehicles[0].state.x, initial_x)
        self.assertEqual(len(env.frames), 1)


if __name__ == "__main__":
    unittest.main()
