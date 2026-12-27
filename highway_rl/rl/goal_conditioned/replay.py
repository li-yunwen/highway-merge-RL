"""Replay frozen actors on CPU with the published goal-conditioned protocol.

    scenario = load_scenario(road=1925, traffic="dense", start="left", target="right")
    trip = replay(scenario)
    print(scenario.goal_x, trip.status, trip.seconds)
"""

from functools import cache
from typing import NamedTuple

import numpy as np
import torch

from highway_rl.rl.a2c.common import ActorCritic, logits
from highway_rl.rl.a2c.end_to_end import commands
from .config import OBSERVATIONS, SELECTED_M, STATUS, checkpoint
from .scenarios import Scenario, load_scenario

__all__ = ["load_scenario", "replay", "actor", "drive"]


@cache
def actor(million, policy="dense"):
    model = ActorCritic(OBSERVATIONS)
    state = torch.load(checkpoint(policy, million), map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model.eval()


@torch.inference_mode()
def drive(env, model, record=None):
    """Apply Gaussian means at 10 Hz. Optionally record reset and each simulation tick."""
    visible = torch.zeros_like(env.tick)
    stopped = torch.zeros_like(env.tick)
    if record is not None:
        record(env, None, None)
    while (env.status == 0).any():
        live = env.status == 0
        obs = env.observe()
        visible += (obs[:, 7::8].sum(1) > 0) & live
        stopped += (env.ego[3] < .1) & live
        a, rate = commands(logits(model, obs)[:, :2])
        env.advance(a.double(), rate.double())
        if record is not None:
            record(env, a, rate)
    return visible, stopped


class Trajectory(NamedTuple):
    """Reset frame followed by one frame per 0.1 s through the terminal tick."""

    states: np.ndarray
    acceleration: np.ndarray
    steering_rate: np.ndarray
    traffic_x: np.ndarray
    entry: float
    status: str

    @property
    def seconds(self):
        return (len(self.states) - 1) / 10


@torch.inference_mode()
def replay(scenario: Scenario, *, policy="mixed", million=SELECTED_M):
    """Run one trip using the selected 94M policy by default."""
    with torch.random.fork_rng(devices=[]):
        model = actor(million, policy)
    env = scenario.reset()
    i = scenario.index
    frames = []

    def record(e, a, rate):
        if len(frames) > e.tick[i].item():
            return
        cars = torch.where(e.slot < e.count[i], e.x[i], torch.nan)
        control = (0., 0.) if a is None else (a[i].item(), rate[i].item())
        frames.append((e.ego[:, i].numpy().copy(), *control, cars.numpy()))

    drive(env, model, record)
    return Trajectory(*map(np.asarray, zip(*frames)), env.entry[i].item(), STATUS[env.status[i].item()])
