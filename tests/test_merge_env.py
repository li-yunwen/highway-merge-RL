import unittest

import numpy as np

from highway_rl.env import MergeEnv, load_assets


class MergeEnvironmentTests(unittest.TestCase):
    def test_original_reset_preserves_original_states(self):
        env = MergeEnv()
        env.reset(seed=0, options={"original": True})
        for actual, template in zip(env.models, load_assets()[2]):
            np.testing.assert_allclose(actual.get_state().as_ndarray(), template.get_state().as_ndarray())

    def test_seed_controls_initial_traffic(self):
        env = MergeEnv()
        first, _ = env.reset(seed=31)
        second, _ = env.reset(seed=31)
        different, _ = env.reset(seed=32)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, different))

    def test_repeatable_trajectory_and_clean_reset(self):
        env = MergeEnv()
        trajectories = []
        for _ in range(2):
            env.reset(seed=31)
            trajectory = []
            for action in [1, 0, 2, 4, 4, 3]:
                obs, reward, terminated, truncated, info = env.step(action)
                trajectory.append((obs.tolist(), reward, info))
                if terminated or truncated:
                    break
            trajectories.append(trajectory)
        self.assertEqual(trajectories[0], trajectories[1])
        env.reset(seed=31)
        self.assertFalse(env.committed)
        self.assertEqual(env.time, 0)

    def test_lane_tracker_can_complete_original_scene(self):
        env = MergeEnv()
        env.reset(seed=0, options={"original": True})
        for _ in range(40):
            _, _, terminated, truncated, info = env.step(4)
            if terminated or truncated:
                break
        self.assertEqual(info["outcome"], "success")
        self.assertLess(info["lateral_error"], 0.4)
        self.assertGreater(info["min_clearance"], 0)

    def test_unsafe_merge_is_detected_as_collision(self):
        env = MergeEnv()
        env.reset(seed=0)
        for _ in range(40):
            _, reward, terminated, truncated, info = env.step(4)
            if terminated or truncated:
                break
        self.assertEqual(info["outcome"], "collision")
        self.assertLess(reward, -70)

    def test_finite_observations_and_finite_horizon(self):
        env = MergeEnv()
        rng = np.random.default_rng(17)
        for seed in range(10):
            obs, _ = env.reset(seed=seed)
            self.assertTrue(env.observation_space.contains(obs))
            for _ in range(40):
                obs, reward, terminated, truncated, info = env.step(int(rng.integers(6)))
                self.assertTrue(env.observation_space.contains(obs))
                self.assertTrue(np.isfinite(reward))
                if terminated or truncated:
                    break
            self.assertIn(info["outcome"], {"success", "collision", "offroad", "timeout"})

    def test_invalid_action_rejected(self):
        env = MergeEnv()
        env.reset(seed=0)
        with self.assertRaises(ValueError):
            env.step(6)


if __name__ == "__main__":
    unittest.main()
