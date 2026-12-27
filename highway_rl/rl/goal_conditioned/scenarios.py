"""Matched road and goal sampling for batch evaluation and individual replays."""

from dataclasses import dataclass, field

import numpy as np
import torch

from highway_rl.simulation.evaluation_sampling import road
from highway_rl.simulation.simulator import INITIAL
from .config import (
    CHUNK, DENSE, GOAL_RANGE, GOAL_SEED, HELDOUT, OVERLAP_SEED, SPARSE_FACTOR, STARTS,
    START_Y, TARGETS, TASKS_PER_ROAD, TRAFFIC, VALIDATION,
)
from .density import DensityGoal
from .environment import GoalMerge


class PairedGoalMerge(GoalMerge):
    def _draw(self, size):
        draws = super()._draw(size)
        if size == INITIAL:
            # The adjacent rows differ only in their target command.
            return tuple(a[::2].repeat_interleave(2, 0) for a in draws)
        return draws


class PairedDensity(PairedGoalMerge, DensityGoal):
    """Share overlap retries while holding each traffic regime fixed."""


def inputs(start):
    """Give all eight tasks the same road, arrival draws and goal distance."""
    files = (DENSE / "roads.npy", DENSE / "traffic.npy")
    if start % CHUNK:
        raise ValueError("Use load_scenario() for individual roads. Evaluation batches must be aligned.")
    if start in VALIDATION and all(p.is_file() for p in files):
        draws = [np.load(p, mmap_mode="c")[start:start + CHUNK] for p in files]
    else:
        draws = [np.asarray(x) for x in zip(*(road(i) for i in range(start, start + CHUNK)))]
    cfg, tape = [torch.from_numpy(x).repeat_interleave(TASKS_PER_ROAD, 0) for x in draws]
    distance = np.random.default_rng(GOAL_SEED + start).uniform(*GOAL_RANGE, CHUNK)
    tasks = torch.tensor([[y, g, d] for d in distance for y in START_Y for g in (0., 3.5)],
                         dtype=torch.double)
    return len(cfg), "cpu", (cfg, tape.transpose(0, 1)), tasks


def environment(start, level, scenario):
    n, device, (cfg, tape), tasks = scenario
    if level == 1:
        # Recorded queues and inflow bypass DensityGoal._draw. Keep the other regimes intact.
        tape = tape.clone()
        tape[0].mul_(SPARSE_FACTOR)
    # Only the overlap retries draw new random numbers on these recorded roads.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(OVERLAP_SEED + start)
        return PairedDensity(n, device, (cfg, tape), tasks, density=level)


@dataclass(frozen=True)
class Scenario:
    """One requested trip within the original matched evaluation batch."""

    road: int
    traffic: str
    start: str
    target: str
    _batch: tuple = field(repr=False, compare=False)

    @property
    def index(self):
        task = STARTS.index(self.start) * len(TARGETS) + TARGETS.index(self.target)
        return (self.road % CHUNK) * TASKS_PER_ROAD + task

    @property
    def goal_x(self):
        return self._batch[3][self.index, 2].item()

    def reset(self):
        base = self.road - self.road % CHUNK
        return environment(base, TRAFFIC.index(self.traffic), self._batch)


def load_scenario(road, traffic, start, target):
    """Reconstruct the matched batch so that goal distances and overlap retries repeat.

    Start names are lower ramp, upper ramp, right or left. Targets are right or left.
    The lane labels from the evaluation CSV are accepted directly.
    """
    if not isinstance(road, (int, np.integer)) or (road not in VALIDATION and road not in HELDOUT):
        raise ValueError(f"Unknown evaluation road {road}")
    road = int(road)
    traffic = traffic.lower()
    start = start.lower().replace("_", " ").removesuffix(" lane").capitalize()
    target = target.lower().removesuffix(" lane").capitalize()
    if traffic not in TRAFFIC:
        raise ValueError(f"Expected one of {TRAFFIC} for traffic")
    if start in TARGETS:
        start += " lane"
    if start not in STARTS or target not in TARGETS:
        raise ValueError(f"Expected start in {STARTS} and target in {TARGETS}")
    base = road - road % CHUNK
    return Scenario(road, traffic, start, target, inputs(base))
