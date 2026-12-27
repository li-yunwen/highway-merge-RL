"""A2C network construction, rollout storage and loss shared by both tasks."""

import gymnasium as gym
import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn

from .config import (
    ENTROPY_WEIGHT, GAMMA, HIDDEN_LAYERS, LEARNING_RATE, MAX_GRAD_NORM,
    RMSPROP_ALPHA, RMSPROP_EPS, VALUE_WEIGHT,
)


def policy(inputs):
    return ActorCriticPolicy(
        gym.spaces.Box(-float("inf"), float("inf"), (inputs,)),
        gym.spaces.Discrete(4),
        lambda _: LEARNING_RATE,
        net_arch=list(HIDDEN_LAYERS),
        activation_fn=torch.nn.ReLU,
        optimizer_class=torch.optim.RMSprop,
        optimizer_kwargs={"eps": RMSPROP_EPS, "alpha": RMSPROP_ALPHA},
    )


def logits(model, x):
    return model.action_net(model.mlp_extractor.forward_actor(x))


class ActorCritic(nn.Module):
    """Four raw actor outputs for the hybrid and end-to-end distributions."""

    def __init__(self, inputs):
        super().__init__()
        base = policy(inputs)
        self.mlp_extractor = base.mlp_extractor
        self.value_net = base.value_net
        self.action_net = base.action_net
        self.optimizer_class = base.optimizer_class
        self.options = dict(lr=base.optimizer.defaults["lr"], **base.optimizer_kwargs)

    def predict_values(self, x):
        return self.value_net(self.mlp_extractor.forward_critic(x))


class Rollout:
    """Subclasses define the environment, batch dimensions and action sampling."""

    def __init__(self, model):
        self.e = e = self.environment(self.num_envs)
        self.model = model
        self.index = torch.zeros(1, device="cuda", dtype=torch.long)
        self.prep = torch.zeros_like(e.tick)
        width = model.mlp_extractor.policy_net[0].in_features
        self.batch = torch.empty(self.steps, e.n, width + 8, device="cuda")
        if isinstance(model, ActorCritic):
            model.optimizer = model.optimizer_class(model.parameters(), **model.options)

    def capture_rollout_graph(self, seed):
        """Warm up and capture one tick, then restart the seeded rollout at step zero."""
        for _ in range(3):
            self.tick()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.tick()
        torch.manual_seed(seed)
        self.e.reset(self.e.tick >= 0)
        self.index.zero_()


def optimize(model, last, r, status, value, selected, entropy, gamma=GAMMA):
    with torch.no_grad():
        g = model.predict_values(last).flatten()
        returns = torch.empty_like(r)
        for i in reversed(range(len(r))):
            g = r[i] + gamma * (status[i] == 0) * g
            returns[i] = g
        adv = returns - value
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    pg = -(adv * selected).mean()
    mse = (returns - value).square().mean()
    loss = pg + VALUE_WEIGHT * mse - ENTROPY_WEIGHT * entropy.mean()
    model.optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    model.optimizer.step()
    return pg, mse
