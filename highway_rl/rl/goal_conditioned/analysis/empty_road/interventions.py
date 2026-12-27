"""Frozen 60M actor, traffic-block interventions and matched empty-road controls."""
from multiprocessing import Pool

import numpy as np
import torch

from highway_rl.rl.goal_conditioned.config import (
    CHUNK, DENSE, OBSERVATIONS, OVERLAP_SEED, TOTAL_M, VALIDATION, WORKERS, checkpoint,
)
from highway_rl.rl.a2c.common import logits
from highway_rl.rl.a2c.end_to_end import commands
from highway_rl.simulation.geometry import OFFSET
from highway_rl.rl.goal_conditioned.replay import actor
from highway_rl.rl.goal_conditioned.scenarios import PairedGoalMerge, inputs

POSITIONS = ('Left ahead','Left behind','Right ahead','Right behind')


class Empty(PairedGoalMerge):
    def _traffic(self, live):
        return self.slot < self.count


class ConstantSpeed(PairedGoalMerge):
    """The only traffic car starts at Ego's initial speed and holds that speed."""
    def _traffic(self, live):
        active = self.slot < self.count
        self.last_x.copy_(self.x)
        self.x.add_(.1 * self.v * (active & live[:,None,None]))
        return active


def action(model, obs):
    return commands(logits(model,obs)[:,:2])


@torch.inference_mode()
def roll(start):
    args=inputs(start)
    n=args[0]
    net=actor(TOTAL_M)
    ends=[]
    tracks=[]
    for case in range(5):
        torch.manual_seed(OVERLAP_SEED+start)
        e=(ConstantSpeed if case else Empty)(*args)
        e.count.zero_()
        if case:
            lane=1-(case-1)//2
            e.count[:,lane]=1
            e.x[:,lane,0]=(50 if case%2 else -50)-OFFSET
            e.last_x[:,lane,0]=e.x[:,lane,0]
            e.v[:,lane,0]=e.ego[3]
        path=np.full((n,201,6),np.nan,np.float32)
        path[:,0,:3]=e.ego[[0,1,3]].T.numpy()
        for t in range(1,201):
            obs=e.observe()
            visible=obs[:,7::8].sum(1)
            if t==1:
                assert (visible==int(case!=0)).all()
                if case:
                    assert obs[:,7+(case-1)*8].all() and not obs[:,10::8].any()
                else:
                    own=obs[:,:7]
            assert t!=1 or torch.equal(obs[:,:7],own)
            a,r=action(net,obs)
            e.advance(a.double(),r.double())
            path[:,t]=torch.stack([*e.ego[[0,1,3]],a,r,visible],1).numpy()
            if e.status.all():
                break
        ends.append(torch.stack([e.status,e.tick,e.goal_x,*e.ego],1).numpy())
        tracks.append(path)
    return np.stack(ends),np.stack(tracks)


@torch.inference_mode()
def check():
    # Force identical actuator inputs while the standard and empty versions are both live.
    net=actor(TOTAL_M)
    args=inputs(0)
    torch.manual_seed(OVERLAP_SEED)
    normal=PairedGoalMerge(*args)
    empty=Empty(*args)
    empty.count.zero_()
    compared=0
    for _ in range(200):
        mask=(normal.status==0)&(empty.status==0)
        if not mask.any():
            break
        obs=normal.observe()
        masked=obs.clone()
        masked[:,7:]=0
        blank=empty.observe()
        assert torch.equal(masked[mask],blank[mask])
        u=action(net,masked)
        for x,y in zip(u,action(net,blank)):
            assert torch.equal(x[mask],y[mask])
        a,r=action(net,obs)
        for e in (empty,normal):
            e.advance(a.double(),r.double())
        assert torch.equal(normal.ego[:,mask],empty.ego[:,mask])
        compared+=int(mask.sum())
    return compared


@torch.inference_mode()
def mask_test():
    rows=[]
    for m in range(1, TOTAL_M + 1):
        ck=torch.load(checkpoint("dense", m),map_location='cpu',weights_only=True)
        rows.append(ck['rollout'][...,:OBSERVATIONS].reshape(-1,OBSERVATIONS))
    obs=torch.cat(rows)
    count=obs[:,7::8].sum(1)
    print('archived',len(obs),torch.bincount(count.long()))
    net=actor(TOTAL_M)
    def outputs(x):
        return torch.stack(action(net,x),1).numpy()*[1,180/np.pi]
    def subsets(x,group):
        values=[]
        for bits in range(2**(max(group)+1)):
            masked=x.clone()
            masked[:,7:]*=torch.tensor([(bits>>g)&1 for g in group])
            values.append(outputs(masked))
        return np.stack(values)
    slots=[j//8 for j in range(32)]
    features=[0,1,2,3,4,5,0,0]*4
    subset=subsets(obs[count==4],slots)
    field=subsets(obs[count==4],features)
    return dict(count=count.numpy(),sizes=np.array([len(r) for r in rows]),subset=subset,field=field,
                full_obs=obs[count==4,:7].numpy(),archived=obs.numpy())


def main():
    torch.set_num_threads(1)
    probes=mask_test()
    probes['checked']=check()
    print('verified ticks',probes['checked'])
    np.savez(DENSE/'empty_probes.npz',**probes)
    with Pool(WORKERS) as pool:
        ends,tracks=[],[]
        for j,(e,tr) in enumerate(pool.imap(roll,VALIDATION[::CHUNK])):
            ends.append(e)
            tracks.append(tr)
            if (j+1)%10==0:
                print((j+1)*80,'sets',flush=True)
    ends=np.concatenate(ends,axis=1)
    tracks=np.concatenate(tracks,axis=1)
    np.savez(DENSE/'empty_drives.npz',ends=ends,tracks=tracks)


@torch.inference_mode()
def lateral_only(start):
    model=actor(TOTAL_M)
    args=inputs(start)
    torch.manual_seed(OVERLAP_SEED+start)
    e=PairedGoalMerge(*args)
    while (e.status==0).any():
        obs=e.observe()
        obs[:,11::8]=0
        a,r=action(model,obs)
        e.advance(a.double(),r.double())
    return torch.stack([e.status,e.tick,e.goal_x,*e.ego],1).numpy()


def lateral_test():
    torch.set_num_threads(1)
    with Pool(WORKERS) as pool:
        outcomes=pool.map(lateral_only,VALIDATION[::CHUNK],chunksize=1)
    np.save(DENSE/'without_lateral_velocity.npy',np.concatenate(outcomes))


if __name__=='__main__':
    main()
    lateral_test()
