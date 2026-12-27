"""Checks for the decision interface, history, and the target-lane objective."""

import unittest
from dataclasses import replace

import numpy as np

from highway_rl.drivers.traffic import DriverParameters
from highway_rl.rl.environment import MergeEnv
from highway_rl.rl.features import FEATURES
from highway_rl.rl.safety import clearance_risk
from highway_rl.rl.scenarios import sample_scenario
from highway_rl.simulation.scenarios import SCENARIOS, TrafficCar


class MergeTests(unittest.TestCase):
    def test_clearance_risk_depends_on_relative_motion(self):
        env = MergeEnv(sample_scenario)
        env.reset(options={"scenario": replace(SCENARIOS[0], ego_x=0, ego_speed=8,
                                              traffic=(TrafficCar(0, 8),))})
        seen = env.sim.observe(0)
        self.assertEqual(clearance_risk(seen), 0)  # parallel travel
        other = seen.neighbors[0]

        def risk(dx, vx):
            car = replace(other, position=(dx, 3.5), velocity=(vx, 0))
            return clearance_risk(replace(seen, neighbors=(car,)))

        self.assertLess(risk(11, 11), risk(11, 5))
        self.assertLess(risk(-11, 5), risk(-11, 11))
        self.assertLess(risk(11, 5), risk(7, 5))

    def test_safety_cost_is_dense(self):
        env = MergeEnv(sample_scenario)
        car = TrafficCar(-73, 8, DriverParameters(desired_speed=8))
        case = replace(SCENARIOS[0], ego_x=-70, ego_speed=8, road="parallel", traffic=(car,))
        env.reset(options={"scenario": case})
        for _ in range(9):
            env.step(4)
        self.assertEqual(len(env.safety_costs), len(env.sim.frames))
        self.assertGreater(sum(env.safety_costs), 0)

    def test_hidden_response_starts_only_after_visible_lateral_motion(self):
        env = MergeEnv(sample_scenario, history=True)
        observations, speeds = [], []
        for preference in (-4, 0, 4):
            params = DriverParameters(desired_speed=8, yielding=max(0, -preference), go_first=max(0, preference))
            car = TrafficCar(-73, 8, params)
            case = replace(SCENARIOS[0], road="parallel", ego_x=-70, ego_speed=8, traffic=(car,))
            env.reset(options={"scenario": case})
            for _ in range(6):
                obs, *_ = env.step(1)
            observations.append(obs)
            self.assertEqual(env.sim.vehicles[1].state.vx, 8)
            env.step(4)
            env.step(4)
            speeds.append(env.sim.vehicles[1].state.vx)
        np.testing.assert_array_equal(observations[0], observations[1])
        np.testing.assert_array_equal(observations[0], observations[2])
        self.assertLess(speeds[0], speeds[1])
        self.assertLess(speeds[1], speeds[2])

    def test_sequential_reference_can_stop_and_reverse_mid_merge(self):
        env = MergeEnv(sample_scenario)
        env.reset(options={"scenario": replace(SCENARIOS[0], road="parallel", traffic=(), ego_speed=8, approach_length=19)})
        for _ in range(5):
            env.step(4)
        self.assertEqual(env.tracker.offset, 0)
        for _ in range(4):
            env.step(4)
        obs, *_ = env.step(1)
        self.assertEqual(env.tracker.offset, 2)
        self.assertAlmostEqual(obs[-FEATURES + 6], 2 / 3.5)
        for _ in range(6):
            env.step(7)
        self.assertEqual(env.tracker.offset, 0)
        self.assertGreater(env.sim.vehicles[0].state.y, 2.8)

    def test_driver_closes_gap_then_brakes_for_cut_in(self):
        env = MergeEnv(sample_scenario)
        car = TrafficCar(-73, 8, DriverParameters(desired_speed=8, go_first=4))
        case = replace(SCENARIOS[0], road="parallel", ego_x=-70, ego_speed=8, traffic=(car,))
        env.reset(options={"scenario": case})
        driver = env.sim.vehicles[1]
        for _ in range(6):
            env.step(4)
        self.assertAlmostEqual(driver.state.vx, 8)
        env.step(4)
        env.step(4)
        self.assertGreater(driver.state.vx, 8)
        env.step(4)
        self.assertLess(driver.state.vx, 8)

    def test_observe_response_and_return_to_center(self):
        env = MergeEnv(sample_scenario)
        speeds = []
        for preference in (0, 4):
            car = TrafficCar(0, 8, DriverParameters(desired_speed=8, yielding=preference))
            case = replace(SCENARIOS[0], road="parallel", ego_x=0, ego_speed=8, traffic=(car,))
            env.reset(options={"scenario": case})
            while env.sim.vehicles[0].state.x < case.opening_x:
                env.step(1)
            env.step(4)
            for _ in range(4):
                env.step(1)
                self.assertGreater(env.sim.vehicles[0].footprint.bounds[1], 1.75)
            speeds.append(env.sim.vehicles[1].state.vx)
            for _ in range(6):
                env.step(7)
            self.assertEqual(env.tracker.offset, 0)
            self.assertAlmostEqual(env.sim.vehicles[0].state.y, 3.5, delta=0.05)
        self.assertGreater(speeds[0], speeds[1])

    def test_simultaneous_shift_and_braking(self):
        env = MergeEnv(sample_scenario)
        env.reset(options={"scenario": replace(SCENARIOS[1], approach_length=3)})
        env.step(1)
        self.assertEqual(env.tracker.offset, 0)
        env.step(3)
        self.assertEqual(env.start_time, 0.5)
        self.assertAlmostEqual(env.sim.vehicles[0].state.vx, 6)

    def test_early_request_does_not_carry_across_the_opening(self):
        env = MergeEnv(sample_scenario, history=True)
        for road in ("ramp", "parallel"):
            case = replace(SCENARIOS[0], road=road, traffic=(), ego_speed=10)
            env.reset(options={"scenario": case})
            for _ in range(4):
                obs, *_ = env.step(5)
            self.assertGreater(env.sim.vehicles[0].state.x, case.opening_x)
            self.assertEqual(obs[-FEATURES + 7], 0)
            self.assertEqual(env.tracker.offset, 0)
            env.step(1)
            self.assertEqual(env.tracker.offset, 0)
            env.step(4)
            self.assertEqual(env.tracker.offset, 0.5)

    def test_history_contains_only_current_episode(self):
        for history in (True, False):
            env = MergeEnv(sample_scenario, history)
            initial, _ = env.reset(seed=0)
            obs, *_ = env.step(2)
            window = obs.reshape(4, FEATURES)
            np.testing.assert_array_equal(window[0], initial[:FEATURES] if history else window[-1])
            self.assertNotEqual(window[-1, 0], initial[0])
            np.testing.assert_array_equal(env.reset(seed=0)[0], initial)

    def test_merge_needs_full_entry_and_alignment(self):
        env = MergeEnv(sample_scenario)
        case = replace(SCENARIOS[0], ego_x=-70, ego_speed=9, traffic=(TrafficCar(-62, 9),))
        env.reset(options={"scenario": case})
        ego, other = env.sim.vehicles
        ego.state.y = 0
        self.assertTrue(env.goal.reached(env.sim.observe(0)))
        ego.state.psi = 0.12
        self.assertFalse(env.goal.reached(env.sim.observe(0)))
        ego.state.psi = 0
        other.state.vx = 6
        self.assertTrue(env.goal.reached(env.sim.observe(0)))
        ego.state.y = 1.5
        self.assertFalse(env.goal.reached(env.sim.observe(0)))

    def test_merge_ends_episode_immediately_and_time_limit(self):
        env = MergeEnv(sample_scenario)
        clear = replace(SCENARIOS[0], traffic=())
        env.reset(options={"scenario": clear})
        for _ in range(40):
            _, reward, done, truncated, info = env.step(4)
            if done or truncated:
                break
        self.assertEqual(info["status"], "success")
        self.assertEqual(info["merge_time"], info["elapsed"])
        self.assertEqual(info["completion_time"], info["elapsed"])
        env.reset(options={"scenario": replace(clear, time_limit=0.3)})
        _, reward, done, truncated, info = env.step(1)
        self.assertIsNone(info["merge_time"])
        self.assertIsNone(info["completion_time"])
        self.assertTrue(truncated)
        self.assertFalse(done)
        self.assertEqual(info["status"], "timeout")
        self.assertLess(reward, 0)
