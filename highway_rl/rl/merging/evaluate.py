"""Deterministic final policies and the entrance rule on identical recorded roads."""
import csv
from functools import cache
from multiprocessing import Pool

import numpy as np
import torch

from highway_rl.baselines import RuleBasedController
from highway_rl.rl.a2c.common import logits
from highway_rl.rl.a2c.actions import acceleration
from highway_rl.rl.a2c.end_to_end import commands
from highway_rl.simulation.evaluation_sampling import road
from .config import (
    CHUNK, HELDOUT, MODELS, N, ROOT, STATUS, STEPS, TRAIN_SEEDS, UPDATES, VALIDATION, WORKERS, folder,
)
from .environment import Merge
from .setup import network

RUNS = [('rule', -1)] + [(kind, seed) for kind in MODELS for seed in TRAIN_SEEDS]


@cache
def load(kind,seed):
    total = N * STEPS[kind] * UPDATES
    state = torch.load(folder(seed,kind)/f'state_{total}.pt',map_location='cpu',weights_only=True)
    net = network(kind)
    net.load_state_dict(state['model'])
    return net.eval()


def roads(start):
    data=[road(i) for i in range(start,start+CHUNK)]
    cfg,tape=[torch.tensor(np.asarray(v)) for v in zip(*data)]
    return cfg,tape.transpose(0,1)


def load_scenario(road):
    """Return the original evaluation batch and the index of this road within it."""
    if not isinstance(road, (int, np.integer)) or (road not in VALIDATION and road not in HELDOUT):
        raise ValueError(f"Unknown evaluation road {road}")
    start = road // CHUNK * CHUNK
    return roads(start), road - start


@torch.inference_mode()
def drive(scenario, kind, seed, capture=()):
    e = Merge(len(scenario[0]),'cpu',scenario)
    if kind == 'rule':
        controller = RuleBasedController(e)
    else:
        net = load(kind, seed)
    traces = {i:[] for i in capture}

    def frame(a,r):
        cars = torch.where(e.slot<e.count,e.x,torch.nan)
        for i,frames in traces.items():
            if len(frames)<=e.tick[i]:
                frames.append((e.ego[:,i].numpy().copy(),float(a[i]),float(r[i]),cars[i].numpy().copy()))
    if traces:
        frame(e.time,e.time)
    record = frame if traces else None
    while (e.status == 0).any():
        if kind == 'rule':
            controller.plan()
            e.follow(controller.acceleration, record)
            continue

        out = logits(net, e.observe())
        if kind == 'slot':
            e.step(out.argmax(1), trace=record)
        elif kind == 'hybrid':
            e.step(out[:, :2].argmax(1), trace=record, acceleration=acceleration(out[:, 2]).double())
        else:
            a, r = commands(out[:, :2])
            a, r = a.double(), r.double()
            e.advance(a, r)
            if record is not None:
                record(a, r)
    return e, traces


def evaluate(start):
    scenario = roads(start)
    rows = []
    for kind,seed in RUNS:
        e,_ = drive(scenario,kind,seed)
        for i,status in enumerate(e.status.tolist()):
            rows.append(dict(split='validation' if start in VALIDATION else 'heldout',road=start+i,
                             model=kind,seed=seed,status=STATUS[status],seconds=int(e.tick[i])/10,
                             ramp=float(e.entry[i]),x=float(e.ego[0,i]),y=float(e.ego[1,i])))
    return rows


def main():
    torch.set_num_threads(1)
    dest=ROOT/'episodes.csv'
    with Pool(WORKERS) as pool, dest.with_suffix('.tmp').open('w') as f:
        for i,rows in enumerate(pool.imap(evaluate,range(VALIDATION.start, HELDOUT.stop, CHUNK))):
            if i==0:
                w=csv.DictWriter(f,rows[0])
                w.writeheader()
            w.writerows(rows)
            message=f'Evaluation {(i+1)*CHUNK:4}/{HELDOUT.stop} roads'
            (ROOT/'progress.txt').write_text(message+'\n')
            print(message,flush=True)
    dest.with_suffix('.tmp').replace(dest)


if __name__=='__main__':
    main()
