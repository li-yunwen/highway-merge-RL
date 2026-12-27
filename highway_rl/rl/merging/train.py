"""One CUDA process per seed. Checkpoints always fall between optimizer updates."""
import argparse
import csv
import json
from time import monotonic

import torch

from highway_rl.rl.checkpoint import save, restore
from .config import CHECKPOINT_UPDATES, MODELS, N, ROOT, TRAIN_SEEDS, UPDATES, folder
from .setup import TYPES, network


def build(kind, seed):
    torch.manual_seed(seed)
    c = TYPES[kind](network(kind).cuda())
    # Include the running preparation timer in the standard environment checkpoint.
    c.e.preparation = c.prep
    c.capture_rollout_graph(seed)
    c.prep.zero_()
    return c


def step(c):
    for _ in range(c.steps):
        c.graph.replay()
    stats = c.update(c.model, c.batch, c.e.observe())
    c.index.zero_()
    return stats


def progress(seed, kind, update, elapsed, rate):
    path = ROOT / f'progress_{seed}.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(model=kind, update=update, elapsed=elapsed, rate=rate)))
    tmp.replace(path)


def train(seed, kind, path, goal=UPDATES, interval=CHECKPOINT_UPDATES):
    path.mkdir(parents=True, exist_ok=True)
    batch = TYPES[kind].steps*N
    latest = max(path.glob('state_*.pt'), key=lambda p:int(p.stem[6:]), default=None)
    if (path/f'state_{goal*batch}.pt').exists():
        return
    c = build(kind, seed)
    total, pending = restore(c, latest) if latest else (0,0)
    assert pending == 0 and total % batch == 0
    start = total//batch
    log = path/'training.csv'
    rows = []
    if start:
        with log.open() as f:
            rows = list(csv.DictReader(f))[:start]
        assert len(rows)==start
    elapsed = float(rows[-1]['seconds']) if rows else 0.
    progress(seed,kind,start,elapsed,0)
    print(kind, 'starting at update',start,flush=True)
    clock = monotonic()
    with log.open('w') as f:
        for i in range(start+1,goal+1):
            stats = step(c)
            duration = monotonic()-clock
            rate = (i-start)*batch/duration
            row = dict(update=i, decisions=i*batch, seconds=elapsed+duration, **stats)
            if i==start+1:
                writer = csv.DictWriter(f,row)
                writer.writeheader()
                writer.writerows(rows)
            writer.writerow(row)
            if i%10==0 or i==start+1 or i==goal:
                f.flush()
                progress(seed,kind,i,elapsed+duration,rate)
            if i%interval==0 or i==goal:
                save(c,i*batch,0,path)
                print(kind, i, 'updates,', i*batch, 'decisions',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('seed',type=int,choices=TRAIN_SEEDS)
    seed=parser.parse_args().seed
    torch.set_num_threads(1)
    print(torch.cuda.get_device_name(),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for kind in MODELS:
            train(seed,kind,folder(seed,kind))
