import unittest

import numpy as np

from highway_rl.scenes import SceneEnv, scene_specs


class SceneAdapterTests(unittest.TestCase):
    def test_all_five_configs_are_loaded_with_original_player_counts(self):
        specs = scene_specs()
        self.assertEqual(len(specs), 5)
        self.assertEqual([len(spec.other_indices) for spec in specs], [2, 4, 5, 7, 17])

    def test_nominal_states_remain_in_original_world_coordinates(self):
        for spec in scene_specs():
            env = SceneEnv(spec)
            obs, _ = env.reset(seed=98)
            self.assertEqual(len(env.models), len(spec.other_indices) + 1)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertGreater(obs[0], 0)
            for model, template in zip(env.models, env.templates):
                np.testing.assert_array_equal(model.get_state().as_ndarray(), template.get_state().as_ndarray())

    def test_downstream_goal_is_extended_to_its_predecessor(self):
        env = SceneEnv(scene_specs()[1])
        self.assertEqual(env.goal_path.lane_ids, (42, 40))
        env.reset(seed=98)
        self.assertLess(env.lateral_error(), 5)

    def test_left_merge_observation_is_mirrored(self):
        env = SceneEnv(scene_specs()[2])
        obs, _ = env.reset(seed=98)
        self.assertEqual(env.mirror, -1)
        self.assertGreater(obs[0], 0)
        before = list(env.slots)
        env.step(1)
        self.assertEqual(before, env.slots)

    def test_submillimeter_map_seam_is_not_reported_as_offroad(self):
        env = SceneEnv(scene_specs()[1])
        env.reset(seed=98)
        for _ in range(4):
            _, _, terminated, truncated, info = env.step(4)
            if terminated or truncated:
                break
        self.assertNotEqual(info["outcome"], "offroad")
        # This footprint crosses a tiny seam in the unbuffered dataset polygons.
        self.assertLess(env.models[0].get_footprint().difference(env.road).area, 0.001)

    def test_perturbations_are_reproducible_and_preserve_valid_starts(self):
        env = SceneEnv(scene_specs()[4])
        a, _ = env.reset(seed=50003, options={"perturb": True})
        states = [model.get_state().as_ndarray() for model in env.models]
        b, _ = env.reset(seed=50003, options={"perturb": True})
        np.testing.assert_array_equal(a, b)
        for model, state in zip(env.models, states):
            np.testing.assert_array_equal(model.get_state().as_ndarray(), state)
        self.assertTrue(env.initial_valid)


if __name__ == "__main__":
    unittest.main()
