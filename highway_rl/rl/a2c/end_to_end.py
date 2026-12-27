"""End-to-end A2C with acceleration and steering rate at every simulation tick."""

from math import e, log, pi

import torch

from highway_rl.rl.a2c.common import Rollout, logits, optimize
from highway_rl.rl.a2c.config import DIRECT_DISCOUNT as DISCOUNT
from highway_rl.rl.a2c.actions import SCALE, acceleration, log_jacobian
from highway_rl.simulation.vehicle import MAX_STEERING_RATE as RATE


def gaussian(out):
    return out[..., :2], out[..., 2:].clamp(-5, 2)


def commands(z):
    # Observations use the reflected lateral axis. Return world steering rate.
    return acceleration(z[..., 0]), -RATE * z[..., 1].tanh()


class DirectRollout(Rollout):
    @torch.no_grad()
    def tick(self):
        env = self.e
        x = env.observe()
        mu, ls = gaussian(logits(self.model, x))
        z = mu + ls.exp() * torch.randn_like(mu)
        a, rate = commands(z)
        r = env.advance(a.double(), rate.double())
        terminal = self.model.predict_values(env.observe()).flatten()
        r += DISCOUNT * terminal * (env.status == 5)
        data = torch.stack((r, env.status, env.time, a, rate, env.ego[3]), 1)
        self.batch.index_copy_(0, self.index, torch.cat((x, z, data.float()), 1)[None])
        self.index.add_(1)
        env.reset(env.status != 0)


def update(model, batch, last, discount=DISCOUNT):
    x, z = batch[..., :-8], batch[..., -8:-6]
    r, status, elapsed, a, rate, speed = batch[..., -6:].unbind(-1)
    actor, critic = model.mlp_extractor(x)
    mu, ls = gaussian(model.action_net(actor))
    noise = (z - mu) * (-ls).exp()

    def jacobian(sample):
        # The shared helper includes the acceleration scale in both coordinates.
        return log_jacobian(sample).sum(-1) + log(RATE / SCALE)

    score = (-0.5 * (noise.square() + log(2 * pi)) - ls).sum(-1) - jacobian(z)
    entropy = (ls + 0.5 * log(2 * pi * e)).sum(-1) + jacobian(mu + ls.exp() * noise.detach())
    value = model.value_net(critic).squeeze(-1)
    pg, mse = optimize(model, last, r, status, value, score, entropy, discount)
    stats = {
        "success": (status == 3).sum(),
        "collision": (status == 1).sum(),
        "offroad": (status == 2).sum(),
        "timeout": (status == 5).sum(),
        "merge_seconds": (elapsed * (status == 3)).sum(),
        "mean_acc": a.mean(),
        "mean_abs_rate": rate.abs().mean(),
        "stopped": (speed == 0).float().mean(),
        "entropy": entropy.mean(),
        "critic_loss": mse,
        "actor_loss": pg,
    }
    return dict(zip(stats, torch.stack(list(stats.values())).detach().tolist()))
