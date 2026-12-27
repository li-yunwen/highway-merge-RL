"""Matched stochastic upper-ramp trips before and after a replayed step."""
import torch
import numpy as np
from torch.nn.utils import parameters_to_vector as flat
from highway_rl.rl.goal_conditioned.config import (
    GRADIENTS as DEST, GRADIENT_STAGES as STAGES, OBSERVATIONS, checkpoint,
)
from highway_rl.rl.a2c.common import ActorCritic, logits
from highway_rl.rl.a2c.end_to_end import gaussian, commands, DISCOUNT
from highway_rl.rl.goal_conditioned.analysis.gradients.measure import parts, assign
from highway_rl.rl.goal_conditioned.density import DensityGoal


@torch.no_grad()
def run(m):
    model=ActorCritic(OBSERVATIONS).cuda()
    model.load_state_dict(torch.load(checkpoint("mixed", m),map_location='cpu',weights_only=True)['model'])
    results=[]
    for after in (False,True):
        if after:
            actor=parts(model)[0]
            with np.load(DEST/f'{m}.npz') as data:
                assign(actor,flat(actor)+torch.tensor(data['actor_first'],device='cuda'))
        torch.manual_seed(8629)
        trips=[]
        for _ in range(4):
            task=torch.empty(4096,3,device='cuda',dtype=torch.double)
            task[:,0]=7
            task[:,1]=0
            task[1::2,1]=3.5
            task[:,2].uniform_(80,150)
            env=DensityGoal(len(task),tasks=task,density=2)
            ret=torch.zeros_like(env.time)
            for i in range(200):
                mu,ls=gaussian(logits(model,env.observe()))
                a,r=commands(mu+ls.exp()*torch.randn_like(mu))
                ret+=DISCOUNT**i*env.advance(a.double(),r.double())
            trips.append(torch.stack([ret,env.status,env.tick],1))
        results.append(torch.cat(trips).cpu().numpy())
    np.save(DEST/f'upper_{m}.npy',np.stack(results))
    print(m,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for m in STAGES:
        run(m)
