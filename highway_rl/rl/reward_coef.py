"""Shared driving rewards per 0.1 s tick and at episode termination."""

TIME_COST = 0.01
PROGRESS_WEIGHT = 0.005
ACCELERATION_COST = 0.002

SUCCESS_REWARD = 10.0
FAILURE_PENALTY = -10.0
TIMEOUT_PENALTY = -5.0
