"""Final-weight comparison, per-seed metrics and smoothed learning curves."""
import csv

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .config import HELDOUT, MODELS, ROOT, TITLES, TRAIN_SEEDS, UPDATES, VALIDATION, WEB, folder

METRICS=('success','collision','departure','timeout')
COLORS=('#125994','#b14d21','#137266')


def stats(rows):
    ok=rows['status']=='success'
    return [*[100*np.mean(rows['status']==k) for k in METRICS],
            rows['seconds'][ok].mean() if ok.any() else np.nan]


def summary(data):
    result={}
    for split in ('validation','heldout'):
        for k in (*MODELS,'rule'):
            scores=[]
            for seed in ([-1] if k=='rule' else TRAIN_SEEDS):
                a=data[(data['split']==split)&(data['model']==k)&(data['seed']==seed)]
                seeds = HELDOUT if split == 'heldout' else VALIDATION
                assert np.array_equal(a['road'],np.asarray(seeds))
                scores.append(stats(a))
            result[split,k]=np.array(scores)
    return result


def metrics(scores):
    with (WEB/'metrics.csv').open('w') as f:
        out=csv.writer(f)
        out.writerow(['split','model','seed',*[s+'_pct' for s in METRICS],'seconds'])
        for (split,k),values in scores.items():
            for j,v in enumerate(values):
                out.writerow([split,k,j if k!='rule' else 'rule',*v])
            if k!='rule':
                out.writerow([split,k,'mean',*values.mean(0)])
                out.writerow([split,k,'sd',*values.std(0,ddof=1)])


def curves(k):
    samples=[]
    for seed in TRAIN_SEEDS:
        a=np.genfromtxt(folder(seed,k)/'training.csv',delimiter=',',names=True)
        assert len(a)==UPDATES
        counts=[a[key].reshape(-1,50).sum(1) for key in ('success','collision','offroad','timeout')]
        samples.append(100*np.stack(counts)/np.sum(counts,axis=0))
    return np.array(samples)


def report(data):
    WEB.mkdir(parents=True,exist_ok=True)
    scores=summary(data)
    metrics(scores)
    plt.rcParams.update({'font.size':9,'text.color':'#182c42','axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42})
    pdf=PdfPages(WEB/'comparison.pdf')
    def text(y,s,size=10,bold=False,x=.065):
        fig.text(x,y,s,fontsize=size,weight='bold' if bold else 'normal',linespacing=1.45)
    def page(i,title):
        nonlocal fig
        fig=plt.figure(figsize=(8.5,11))
        text(.95,'HIGHWAY MERGING     /     A2C                                  LOWER RAMP    •    IMMEDIATE MERGE',9,True)
        text(.893,title,19,True)
        text(.034,f'ORIGINAL TRAFFIC     /     FINAL WEIGHTS                                                     {i}   /   3',8)
    def table(y,rows,dy=.031):
        for j,row in enumerate(rows):
            for x,s in zip([.065,.265,.41,.554,.695,.838],row):
                text(y-j*dy,s,8.6,j==0,x)
    def close():
        pdf.savefig(fig)
        plt.close(fig)
    fig=None
    header=['Controller','Finish (%)','Crash (%)','Off road (%)','Timeout (%)','Time (s)']
    page(1,'Which controls should the policy learn?')
    text(.82,'Each controller starts on the lower ramp. Success requires the whole vehicle inside the right lane\nwith absolute heading below 5°. Episodes stop immediately at success, collision, departure or 20 s.')
    for j,split in enumerate(['heldout','validation']):
        y=.752-j*.25
        text(y,['Held-out roads   /   1000–1999','Validation roads   /   0–999'][j],13,True)
        rows=[header]
        for k,title in zip((*MODELS,'rule'),TITLES):
            row=[title]
            for v in scores[split,k].T:
                row.append('—' if np.isnan(v).any() else f'{v[0]:.2f}' if k=='rule' else
                           f'{v.mean():.2f} ± {v.std(ddof=1):.2f}')
            rows.append(row)
        table(y-.047,rows,.034)
    text(.245,'Reading the comparison',12,True)
    text(.162,'For each trained model, entries are the mean ± sample standard deviation over three independently\ntrained seeds. Each seed drives all 1,000 roads using deterministic actions. Time averages successful\nmerges within each seed. A dash indicates a seed with no finishes. The rule runs once per road.',9.5)
    text(.083,'All controllers see the same initial traffic and inflow draws. IDM vehicles react to Ego independently\nin each rollout. The rule checks current and projected gaps, selects a following speed and tracks\na cubic path with PD steering. The two sets use disjoint roads drawn from the same distribution.',9.5)
    close()
    page(2,'Training under equal update budgets')
    text(.823,'Each line shows the mean across three seeds. Circles represent 50-update windows of completed\ntraining episodes with sampled actions. Thin lines show individual seeds.',9.5)
    plots=[fig.add_axes([.135+.442*(i%2),.585-.264*(i//2),.356,.178]) for i in range(4)]
    for k,title,color in zip(MODELS,TITLES,COLORS):
        values=curves(k)
        for i,ax in enumerate(plots):
            x=np.arange(50,UPDATES+1,50)
            ax.plot(x,values[:,i].T,color=color,lw=.42)
            ax.plot(x,values[:,i].mean(0),color=color,lw=1.5,marker='o',ms=2,label=title)
            ax.set(ylabel=METRICS[i].title()+' (%)',xlabel='Optimizer updates',ylim=(-2,102),xlim=(0,UPDATES))
    fig.legend(*plots[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.795),ncol=3,frameon=False)
    text(.239,'What changes across models',12,True)
    text(.15,'Slot chooses preparation or one of three gaps. GapTracker controls acceleration. Hybrid chooses\npreparation or commitment and directly controls acceleration. Both decide at 2 Hz and track the\npath at 10 Hz. End-to-End commands acceleration and steering rate at 10 Hz. Limits are −8 to +5\nm/s² and ±0.5 rad/s. The simulator advances in 0.1 s ticks.',9)
    text(.073,'Each model uses 32 environments and 2,500 updates. Slot and Hybrid use 25 decisions per rollout\n(2M total). End-to-End uses 125 (10M total). All budgets represent 10M nominal physics ticks.\nTerminals may shorten the five-tick actions.',9)
    close()
    page(3,'Individual training seeds')
    for j,split in enumerate(('heldout','validation')):
        text(.834-.342*j,split.title(),12,True)
        rows=[header]
        for k,title in zip(MODELS,TITLES):
            for seed,v in enumerate(scores[split,k]):
                rows.append([f'{title}   /   {seed}',*[f'{s:.2f}' if np.isfinite(s) else '—' for s in v]])
        table(.795-.342*j,rows,.027)
    text(.147,'The 21 inputs describe speed, heading, steering, lateral position, ramp distance and the nearest\nvisible leader and follower in the right lane (60 m radius). Actor and critic each use two 128-unit\nReLU layers. RMSprop uses 0.0003, entropy 0.02, value weight 0.5 and gradient norm cap 0.5.',9)
    text(.067,'Each tick pays −0.01 + 0.005 Δx − 0.002 a². Success adds 10, crash or departure subtracts 10, and\ntimeout subtracts 5 with critic bootstrapping. The discount is 0.99 per 0.5 s or its fifth root per tick\nfor End-to-End. Seeds 0, 1 and 2 start from random weights.',9)
    close()
    pdf.close()


if __name__=='__main__':
    report(np.genfromtxt(ROOT/'episodes.csv',delimiter=',',names=True,dtype=None,encoding='utf8'))
