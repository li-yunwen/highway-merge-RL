"""Mixed -10 continuation with a tenfold smaller RMSprop learning rate."""
from shutil import copyfile

import torch
from torch.nn.utils import parameters_to_vector

from highway_rl.rl.a2c.common import logits
from highway_rl.rl.a2c.end_to_end import gaussian
from ...config import LOW, LR_START_M, OBSERVATIONS, REDUCED_LR, checkpoint
from ...rollout import DensityRollout


def policy_kl(old, new):
    # The two policies share the same invertible tanh and actuator scaling.
    mu, log_std = old
    other, other_std = new
    d = (log_std - other_std).double()
    loc = (mu - other).double() * (-other_std.double()).exp()
    return .5 * (torch.expm1(2*d) - 2*d + loc.square()).sum(-1).mean()


class MeasuredRollout(DensityRollout):
    def __init__(self, n):
        super().__init__(n)
        self.actor = list(self.model.mlp_extractor.policy_net.parameters()) + list(self.model.action_net.parameters())
        self.squares = {}
        for p in self.model.parameters():
            p.register_hook(lambda grad, p=p: self.record(p, grad))

    def record(self, p, grad):
        self.squares[p] = grad.detach().square().sum()

    def learn(self, steps):
        # restore() has already loaded the original optimizer, including its LR.
        for group in self.model.optimizer.param_groups:
            group['lr'] = REDUCED_LR
        obs = self.batch[:steps, :, :OBSERVATIONS]
        with torch.no_grad():
            before = parameters_to_vector(self.actor)
            old = gaussian(logits(self.model, obs))
        self.squares.clear()
        stats = super().learn(steps)
        with torch.no_grad():
            new = gaussian(logits(self.model, obs))
            delta = parameters_to_vector(self.actor) - before
            stats.update(policy_kl=policy_kl(old, new).item(),
                         actor_update_norm=delta.norm().item(),
                         actor_grad_norm=torch.stack([self.squares[p] for p in self.actor]).sum().sqrt().item(),
                         global_grad_norm=torch.stack(list(self.squares.values())).sum().sqrt().item())
        return stats


def prepare():
    """Start from the exact mixed 90M checkpoint, including its pending rollout."""
    source = checkpoint("mixed", LR_START_M)
    if (LOW / source.name).exists():
        return
    if not source.is_file():
        raise FileNotFoundError(f"Run --traffic mixed --extend to 90M to create {source}")
    LOW.mkdir(parents=True, exist_ok=True)
    temp = LOW / "initial.tmp"
    copyfile(source, temp)
    temp.replace(LOW / source.name)
