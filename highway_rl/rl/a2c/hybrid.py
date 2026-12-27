"""Hybrid A2C with a commitment decision and continuous acceleration."""

from math import e, log, pi

import torch

from highway_rl.rl.a2c.common import logits, optimize
from highway_rl.rl.a2c.actions import acceleration, log_jacobian
from highway_rl.rl.a2c.slot import SlotRollout


def heads(out):
    return out[..., :2].log_softmax(-1), out[..., 2], out[..., 3].clamp(-5, 2)


def objective(out, a, z, before):
    lp, mu, ls = heads(out)
    noise = (z - mu) * (-ls).exp()
    score = -0.5 * (noise.square() + log(2 * pi)) - ls - log_jacobian(z)
    # Reparameterize only the entropy estimate. The score uses the fixed sample.
    entropy = ls + 0.5 * log(2 * pi * e) + log_jacobian(mu + ls.exp() * noise.detach())
    score += before * lp.gather(-1, a.long().unsqueeze(-1)).squeeze(-1)
    entropy -= before * (lp.exp() * lp).sum(-1)
    return score, entropy


class HybridRollout(SlotRollout):
    def sample(self, x, before):
        lp, mu, ls = heads(logits(self.model, x))
        a = (before & (torch.rand_like(mu) < lp[:, 1].exp())).long()
        z = mu + ls.exp() * torch.randn_like(mu)
        reward, _ = self.e.step(a, acceleration=acceleration(z).double())
        return a, reward, z


def update(model, batch, last):
    x = batch[..., :-8]
    a, r, status, elapsed, prep, z, before, _ = batch[..., -8:].unbind(-1)
    actor, critic = model.mlp_extractor(x)
    out = model.action_net(actor)
    selected, entropy = objective(out, a, z, before)
    value = model.value_net(critic).squeeze(-1)
    pg, mse = optimize(model, last, r, status, value, selected, entropy)
    acc = acceleration(z)
    stats = {
        "success": (status == 3).sum(),
        "collision": (status == 1).sum(),
        "offroad": (status == 2).sum(),
        "timeout": (status == 5).sum(),
        "prep_seconds": (prep * (status != 0)).sum(),
        "merge_seconds": (elapsed * (status == 3)).sum(),
        "before": before.sum(),
        "p_prepare": (heads(out)[0][..., 0].exp() * before).sum() / before.sum().clamp_min(1),
        "mean_acc": acc.mean(),
        "brake": (acc < 0).float().mean(),
        "stopped": (x[..., 0] == 0).float().mean(),
        "entropy": entropy.mean(),
        "critic_loss": mse,
        "actor_loss": pg,
    }
    return dict(zip(stats, torch.stack(list(stats.values())).detach().tolist()))
