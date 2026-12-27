"""Single lower entrance, original traffic, 21 inputs and immediate completion."""
from highway_rl.rl.a2c import end_to_end, hybrid, slot
from highway_rl.rl.a2c.common import ActorCritic, policy
from .config import MODELS, N, OBSERVATIONS, STEPS
from .environment import Merge


def network(kind):
    return policy(OBSERVATIONS) if kind == "slot" else ActorCritic(OBSERVATIONS)


class Slot(slot.SlotRollout):
    environment, num_envs, steps = Merge, N, STEPS["slot"]
    update = staticmethod(slot.update)


class Hybrid(hybrid.HybridRollout):
    environment, num_envs, steps = Merge, N, STEPS["hybrid"]
    update = staticmethod(hybrid.update)


class Direct(end_to_end.DirectRollout):
    environment, num_envs, steps = Merge, N, STEPS["direct"]
    update = staticmethod(end_to_end.update)


TYPES = dict(zip(MODELS, (Slot, Hybrid, Direct)))
