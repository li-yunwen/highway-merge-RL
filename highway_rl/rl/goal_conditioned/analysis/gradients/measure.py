"""Frozen Mixed A2C gradient diagnostics. Never write training checkpoints."""
import csv
from math import e, log, pi
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as flat

from highway_rl.rl.a2c.config import ENTROPY_WEIGHT, MAX_GRAD_NORM, VALUE_WEIGHT
from highway_rl.rl.goal_conditioned.config import (
    GRADIENTS as DEST, GRADIENT_STAGES as STAGES, MIXED, N, OBSERVATIONS, STEPS, checkpoint,
)
from highway_rl.rl.a2c.actions import SCALE, log_jacobian
from highway_rl.rl.checkpoint import restore
from highway_rl.rl.a2c.end_to_end import DISCOUNT, RATE, gaussian
from highway_rl.rl.goal_conditioned.rollout import DensityRollout



def parts(model):
    return [list(net.parameters())+list(head.parameters()) for net,head in
            [(model.mlp_extractor.policy_net,model.action_net),
             (model.mlp_extractor.value_net,model.value_net)]]


def snapshot(model):
    return [flat(ps).detach().clone() for ps in parts(model)]


def replay(m):
    c=DensityRollout(N)
    total,n=restore(c,checkpoint("mixed", m))
    c.collect(STEPS-n)
    before=snapshot(c.model)
    stats=c.learn(STEPS)
    delta=[v-u for v,u in zip(snapshot(c.model),before)]
    with (MIXED/'training.csv').open() as f:
        row=next((r for r in csv.DictReader(f) if int(r['decisions'])>total),None)
    if row:
        print(m,'log',[(k,stats[k],row[k]) for k in ('success','actor_loss','critic_loss')])
        matched=int(row['decisions'])==total+(STEPS-n)*N and all(
            np.isclose(v,float(row[k]),rtol=1e-5,atol=1e-6) for k,v in stats.items())
    else:
        matched=False
    print(m,'matched',matched)
    return delta,matched


class Samples(DensityRollout):
    def __init__(self):
        self.task=torch.zeros(1024,dtype=torch.long,device='cuda')
        self.labels=torch.empty(STEPS,1024,dtype=torch.long,device='cuda')
        super().__init__(1024)

    def tick(self):
        env=self.e
        origin=(env.ego[1]/3.5).round().long()
        # Physical starts -1, 2, 0, 1 map to lower, upper, right, left.
        start=torch.where(origin==-1,0,torch.where(origin==2,1,origin+2))
        self.task.copy_(torch.where(env.tick==0,2*start+(env.goal_y>0).long(),self.task))
        self.labels.index_copy_(0,self.index,self.task[None])
        super().tick()


def losses(net,x,z,adv,target,noise):
    actor,critic=net.mlp_extractor(x)
    mu,ls=gaussian(net.action_net(actor))
    value=net.value_net(critic).squeeze(-1)
    jac=lambda u: log_jacobian(u).sum(-1)+log(RATE/SCALE)
    score=(-.5*(((z-mu)/ls.exp()).square()+log(2*pi))-ls).sum(-1)-jac(z)
    entropy=(ls+.5*log(2*pi*e)).sum(-1)+jac(mu+ls.exp()*noise)
    return -adv*score-ENTROPY_WEIGHT*entropy,VALUE_WEIGHT*(target-value).square()


@torch.no_grad()
def prepare(net,b,last):
    x, z = b[..., :OBSERVATIONS], b[..., -8:-6]
    r, status = b[..., -6], b[..., -5]
    v=net.predict_values(x).squeeze(-1)
    g=net.predict_values(last).flatten()
    target=torch.empty_like(r)
    for i in reversed(range(len(r))):
        g=r[i]+DISCOUNT*(status[i]==0)*g
        target[i]=g
    adv=target-v
    adv=(adv-adv.mean())/(adv.std()+1e-8)
    mu,ls=gaussian(net.action_net(net.mlp_extractor.forward_actor(x)))
    return [a.flatten(0,1) for a in (x,z,adv,target,(z-mu)/ls.exp())]


def assign(params,v):
    for p,w in zip(params,v.split([p.numel() for p in params])):
        p.copy_(w.view_as(p))


def analyze(m,c):
    first,matched=replay(m)
    state=torch.load(checkpoint("mixed", m),map_location='cuda',weights_only=True)
    net=c.model
    net.load_state_dict(state['model'])
    ps=parts(net)
    before=snapshot(net)
    torch.manual_seed(41000+m)
    c.e.reset(c.e.tick>=0)
    gradients,steps,counts,finite=[],[],[],[]
    for group in range(4):
        for _ in range(3):
            c.index.zero_()
            c.collect(STEPS)
        final=c.e.observe()
        for j in range(0,c.num_envs,N):
            sl=slice(j,j+N)
            data=prepare(net,c.batch[:,sl],final[sl])
            labels=c.labels[:,sl].flatten()
            count=labels.bincount(minlength=8)
            counts.append(count)
            obj=losses(net,*data)
            task_losses=[v.new_zeros(8).scatter_add_(0,labels,v)/count.clamp_min(1) for v in obj]
            grads=[torch.stack([flat(torch.autograd.grad(v,params,retain_graph=True)) for v in vals])
                   for vals,params in zip(task_losses,ps)]
            gradients.append(grads)
            net.optimizer.zero_grad()
            sum(v.mean() for v in obj).backward()
            for grad,params in zip(grads,ps):
                torch.testing.assert_close(count.float()@grad/(N*STEPS),flat([p.grad for p in params]),atol=2e-5,rtol=2e-4)
            torch.nn.utils.clip_grad_norm_(net.parameters(),MAX_GRAD_NORM)
            # Restore the checkpoint's RMS statistics before every independent update.
            import copy
            net.optimizer.load_state_dict(copy.deepcopy(state['optimizer']))
            net.optimizer.step()
            steps.append([v-u for v,u in zip(snapshot(net),before)])
            with torch.no_grad():
                for params,base,d in zip(ps,before,first):
                    assign(params,base+d)
                changed=losses(net,*data)
                finite.append(torch.stack([v.new_zeros(8).scatter_add_(0,labels,w-v)/count.clamp_min(1)
                                           for v,w in zip(obj,changed)]))
                for params,base in zip(ps,before):
                    assign(params,base)
        print(m,group+1,flush=True)
    arrays=dict(count=torch.stack(counts),finite=torch.stack(finite))
    for i,name in enumerate(['actor','critic']):
        arrays[name]=torch.stack([g[i] for g in gradients])
        arrays[name+'_step']=torch.stack([g[i] for g in steps])
        arrays[name+'_first']=first[i]
    np.savez(DEST/f'{m}.npz',matched=matched,**{k:v.detach().cpu().numpy() for k,v in arrays.items()})


if __name__=='__main__':
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        c=Samples()
        for m in STAGES:
            analyze(m,c)
