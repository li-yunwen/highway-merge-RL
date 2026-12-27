"""Feedback checks and validation of the fixed scenario starts."""

from collections import Counter
from dataclasses import replace
import unittest

from shapely.geometry import Polygon

from highway_rl.baselines.pd import PDDriver
from highway_rl.simulation.env import Environment
from highway_rl.simulation.observation import Observation, ObservedVehicle
from highway_rl.simulation.scenarios import SCENARIOS, build_scene


class PDTests(unittest.TestCase):
    def test_free_cruise_feedback(self):
        scene = build_scene(SCENARIOS[0])
        command = PDDriver(*scene.routes, SCENARIOS[0].opening_x).control(Environment(scene).observe(0))
        self.assertAlmostEqual(command.acceleration, 1.6)

    def test_slower_leader_produces_braking(self):
        scene = build_scene(SCENARIOS[0])
        vehicle = scene.vehicles[0]
        leader = ObservedVehicle(1, (vehicle.state.x + 13, 3.5), (5, 0), 0, 5, 2)
        observation = Observation(0, vehicle, (leader,), 60)
        self.assertLess(PDDriver(*scene.routes, SCENARIOS[0].opening_x).control(observation).acceleration, 0)

    def test_closing_rear_car_delays_the_same_lane_change(self):
        scene = build_scene(SCENARIOS[1])
        vehicle = scene.vehicles[0]
        vehicle.state.x = SCENARIOS[1].opening_x
        for speed, starts in [(7, True), (12, False)]:
            rear = ObservedVehicle(1, (vehicle.state.x - 15, 0), (speed, 0), 0, 5, 2)
            driver = PDDriver(*scene.routes, SCENARIOS[1].opening_x)
            command = driver.control(Observation(0, vehicle, (rear,), 60))
            self.assertEqual(command.steering_rate < 0, starts)
            if not starts:
                self.assertIsNone(driver.start_x)
                vehicle.state.x += 20
                driver.control(Observation(0, vehicle, (), 60))
                self.assertEqual(driver.start_x, vehicle.state.x)

    def test_enters_target_lane_on_both_roads(self):
        for road in ("ramp", "parallel"):
            scene = build_scene(replace(SCENARIOS[0], traffic=(), road=road))
            env = Environment(scene)
            driver = PDDriver(*scene.routes, SCENARIOS[0].opening_x)
            for _ in range(60):
                frame = env.step([driver.control(env.observe(0))])
                self.assertFalse(frame.offroad)
            self.assertGreaterEqual(driver.start_x, SCENARIOS[0].opening_x)
            self.assertTrue(Polygon(scene.lane_polygons[1]).covers(env.vehicles[0].footprint))

    def test_scenario_bank_has_five_valid_starts_per_level(self):
        self.assertEqual(Counter(s.level for s in SCENARIOS), dict(simple=5, medium=5, crowded=5))
        self.assertEqual(len({s.identifier for s in SCENARIOS}), 15)
        for scenario in SCENARIOS:
            frame = Environment(build_scene(scenario)).frames[0]
            self.assertFalse(frame.collision, scenario.identifier)
            self.assertFalse(frame.offroad, scenario.identifier)


if __name__ == "__main__":
    unittest.main()
