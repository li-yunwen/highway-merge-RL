"""Increase the collision penalty only for this mixed-traffic run."""
from ...config import ABLATION_PENALTY
from ...density import DensityGoal
from ...rollout import DensityRollout


class CollisionGoal(DensityGoal):
    collision_reward = ABLATION_PENALTY


class CollisionRollout(DensityRollout):
    environment = CollisionGoal
