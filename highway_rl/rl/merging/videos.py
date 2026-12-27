"""Select matched held-out merges and build the four-controller gallery."""

import numpy as np
import torch

from highway_rl.rendering.merging import render
from .config import HELDOUT, MODELS, ROOT, STATUS, TITLES, TRAIN_SEEDS, WEB
from .evaluate import drive, load_scenario


def examples(data):
    # Same four held-out roads for all seeds. Rank by agreement and ramp length.
    rows=data[data['split']=='heldout']
    keys=[(k,s) for k in MODELS for s in TRAIN_SEEDS]+[('rule',-1)]
    groups=[rows[(rows['model']==k)&(rows['seed']==s)] for k,s in keys]
    status=np.stack([g['status'] for g in groups])
    wins=(status=='success').sum(0)
    length=groups[0]['ramp']
    chosen=[]
    for score in (wins,-abs(wins-5),-length,length):
        idx=next(i for i in np.argsort(-score,kind='stable') if i not in chosen)
        chosen.append(idx)
    return [HELDOUT.start+i for i in chosen]


def gallery(data,selected):
    WEB.mkdir(exist_ok=True,parents=True)
    sections=[]
    for road in selected:
        scenario, i = load_scenario(road)
        records=data[data['road']==road]
        def replay(kind,seed):
            env,traces=drive(scenario,kind,seed,[i])
            row=records[(records['model']==kind)&(records['seed']==seed)][0]
            assert row['status']==STATUS[int(env.status[i])]
            assert len(traces[i])==round(row['seconds']*10)+1
            np.testing.assert_allclose(env.ego[:2,i].numpy(),[row['x'],row['y']],atol=1e-6)
            return traces[i],row['ramp'],row['status']
        rule=replay('rule',-1)
        for seed in TRAIN_SEEDS:
            views=[replay(k,seed) for k in MODELS]+[rule]
            name=f'road_{road}_seed_{seed}.mp4'
            render(WEB / name, views, TITLES)
            sections.append(f'<section><h2>Road {road} · Ramp {rule[1]:.1f} m · Seed {seed}</h2>'
                            f'<video controls preload="metadata" playsinline src="{name}"></video></section>')
            print(name,flush=True)
    (WEB/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Highway merging</title>
<style>body{font:17px/1.5 system-ui;color:#162d46;max-width:1150px;margin:3em auto;padding:0 3%}
h2{font-size:1.1em;margin-top:2em}video{width:100%}a{color:#125994}</style>
<h1>Highway merging · Final policies</h1><a href="comparison.pdf">Experiment report</a>
<p>All four panels share one 10 Hz clock. Each panel freezes at its first terminal event.
The orange car is Ego. Traffic starts identically and responds independently in each view.</p>
<p>The same four held-out roads appear for all three seeds. Selection covers the most finishes,
a split outcome, a short ramp and a long ramp.</p>'''+''.join(sections)+'</html>')


if __name__=='__main__':
    torch.set_num_threads(1)
    data=np.genfromtxt(ROOT/'episodes.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    gallery(data,examples(data))
