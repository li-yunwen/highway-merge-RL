"""Categorical gap selection and its A2C objective for single-ramp merging."""

import torch

from .common import Rollout, logits, optimize
from .config import GAMMA


class SlotRollout(Rollout):
    def sample(self, x, before):
        a = (torch.rand(self.num_envs, 1, device="cuda") >= logits(self.model, x).softmax(1).cumsum(1)[:, :-1]).sum(
            1
        )
        r, shift = self.e.step(a)
        return a, r, shift

    @torch.no_grad()
    def tick(self):
        e = self.e
        x = e.observe()
        before = e.lane == 0
        a, r, extra = self.sample(x, before)
        self.prep.add_(before & (a == 0))
        done = e.status != 0
        # SB3 treats time-limit truncation as a bootstrapped final transition.
        terminal = self.model.predict_values(e.observe()).flatten()
        r += GAMMA * terminal * (e.status == 5)
        data = torch.stack((a, r, e.status, e.time, self.prep * 0.5, extra, before, terminal), 1)
        self.batch.index_copy_(0, self.index, torch.cat((x, data.float()), 1)[None])
        self.index.add_(1)
        self.prep.masked_fill_(done, 0)
        e.reset(done)


def update(model, batch, last):
    x = batch[:, :, :-8]
    a, r, status, elapsed, prep, shift, before, _ = batch[:, :, -8:].unbind(2)
    pi, v = model.mlp_extractor(x)
    value = model.value_net(v).squeeze(-1)
    logp = model.action_net(pi).log_softmax(-1)
    p = logp.exp()
    entropy = -(p * logp).sum(-1)
    selected = logp.gather(2, a.long().unsqueeze(2)).squeeze(2)
    pg, mse = optimize(model, last, r, status, value, selected, entropy)
    done = status != 0
    stats = {
        "success": (status == 3).sum(),
        "collision": (status == 1).sum(),
        "offroad": (status == 2).sum(),
        "timeout": (status == 5).sum(),
        "prep_seconds": (prep * done).sum(),
        "prepared": ((prep > 0) & done).sum(),
        "merge_seconds": (elapsed * (status == 3)).sum(),
        "entropy": entropy.mean(),
        "critic_loss": mse,
        "actor_loss": pg,
        "current_gap": (shift == 0).sum(),
        "behind_gap": (shift == -1).sum(),
        "ahead_gap": (shift == 1).sum(),
        "before": before.sum(),
        "reward": r.mean(),
    }
    for j, key in enumerate(["prepare", "current", "behind", "ahead"]):
        stats[key] = (a == j).sum()
        stats["p_" + key] = p[:, :, j].mean()
        stats["initial_" + key] = (p[:, :, j] * before).sum()
    return dict(zip(stats, torch.stack(list(stats.values())).detach().tolist()))
