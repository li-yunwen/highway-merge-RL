"""CUDA rollouts shared by the goal-conditioned experiments."""
import torch

from highway_rl.rl.a2c.common import ActorCritic
from highway_rl.rl.a2c.end_to_end import DirectRollout, update
from .config import OBSERVATIONS, STEPS, TRAIN_SEED
from highway_rl.rl.goal_conditioned.density import DensityGoal
from highway_rl.rl.goal_conditioned.environment import GoalMerge


class GoalRollout(DirectRollout):
    environment = GoalMerge
    inputs = OBSERVATIONS
    steps = STEPS

    def __init__(self, n):
        torch.manual_seed(TRAIN_SEED)
        self.num_envs = n
        super().__init__(ActorCritic(self.inputs).cuda())
        self.capture_rollout_graph(TRAIN_SEED)

    def collect(self, steps):
        for _ in range(steps):
            self.graph.replay()
            # A variable number of rejection draws cannot be captured in the graph.
            self.e.resample_overlaps(self.e.tick == 0)

    def learn(self, steps):
        stats = update(self.model, self.batch[:steps], self.e.observe())
        self.index.zero_()
        stats["miss"] = (self.batch[:steps, :, -5] == 4).sum().item()
        stats["travel_seconds"] = stats.pop("merge_seconds")
        return stats


class DensityRollout(GoalRollout):
    environment = DensityGoal
