"""Replay matched 60M dense and empty roads to build audit_60m.npz."""
import csv
from multiprocessing import Pool

import numpy as np
import torch

from highway_rl.rl.goal_conditioned.config import (
    CHUNK, DENSE, OVERLAP_SEED, STARTS, STATUS, TARGETS, TOTAL_M, VALIDATION, WORKERS,
)
from highway_rl.rl.a2c.common import logits
from highway_rl.rl.a2c.end_to_end import commands
from highway_rl.simulation.geometry import contact_details
from highway_rl.rl.goal_conditioned.replay import actor
from .interventions import Empty
from highway_rl.rl.goal_conditioned.scenarios import PairedGoalMerge, inputs


def contacts(e, initial):
    hits, other, dx = contact_details(e.ego, e.x, e.ty, e.slot < e.count)
    assert torch.equal(hits.any((1, 2)) | other, e.status == 1)
    rows=[]
    for i,l,k in hits.nonzero().tolist():
        rows.append([i,l,k,dx[i,l,k].item(),initial[i,l,k].item(),e.v[i,l,k].item()])
    return rows,other.numpy()


@torch.inference_mode()
def replay(start):
    n,device,scenario,tasks=inputs(start)
    model=actor(TOTAL_M)
    result={}
    for kind,cls in [('traffic',PairedGoalMerge),('empty',Empty)]:
        torch.manual_seed(OVERLAP_SEED+start)
        e=cls(n,device,scenario,tasks)
        if kind=='empty':
            e.count.zero_()
        initial=torch.where(e.slot<e.count,e.x,torch.nan)
        traj=np.full((n,201,7),np.nan,dtype=np.float32)
        traj[:,0,:5]=e.ego.T.numpy()
        for t in range(1,201):
            a,r=commands(logits(model,e.observe())[:,:2])
            e.advance(a.double(),r.double())
            traj[:,t,:5]=e.ego.T.numpy()
            traj[:,t,5]=a.numpy()
            traj[:,t,6]=r.numpy()
            if e.status.all():
                break
        if kind=='traffic':
            hits,other=contacts(e,initial)
            result['other']=other
            result['hits']=np.array([[start*8+i,*rest] for i,*rest in hits]).reshape(-1,6)
        result[kind]=traj
        result[kind+'_end']=torch.stack([e.status,e.tick,e.goal_x,*e.ego],1).numpy()
    return result


def collect():
    torch.set_num_threads(1)
    with Pool(WORKERS) as pool:
        batches=[]
        for b in pool.imap(replay,VALIDATION[::CHUNK]):
            batches.append(b)
            if len(batches)%10==0:
                print(80*len(batches),'pairs',flush=True)
    data={key:np.concatenate([b[key] for b in batches]) for key in batches[0]}
    with (DENSE/'crossing_60m.csv').open() as f:
        rows=list(csv.DictReader(f))
    for i,(r,end) in enumerate(zip(rows,data['traffic_end'],strict=True)):
        status,tick,d,x,y=end[:5]
        assert (int(r['road']),r['origin'],r['target'])==(i//8,STARTS[i%8//2],TARGETS[i%2])
        assert STATUS[int(status)]==r['status'] and tick==round(float(r['seconds'])*10)
        assert d==float(r['goal_x']) and abs(y-float(r['y']))<1e-8
    np.savez(DENSE/'audit_60m.npz',**data)


if __name__=='__main__':
    collect()
