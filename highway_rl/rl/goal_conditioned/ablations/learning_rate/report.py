"""Paired 90–100M learning-rate comparison on original-density roads."""
import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from highway_rl.rl.goal_conditioned.config import EXTENDED_M, LOW, LR_START_M, MIXED, POLICIES, destination

MS = np.arange(LR_START_M, EXTENDED_M + 1)
PDF = LOW / 'goal_merge_lr01.pdf'


def read(folder, m):
    paired = destination(("mixed", "learning-rate"), m, "validation", "dense")
    if paired.is_file():
        label = POLICIES["mixed" if folder == MIXED else "learning-rate"][1]
        with paired.open() as f:
            rows = [row for row in csv.DictReader(f) if row["policy"] == label]
    else:
        with (folder/'validation_dense'/f'{m}m.csv').open() as f:
            rows = list(csv.DictReader(f))
    keys = [(r['road'], r['origin'], r['target'], r['goal_x']) for r in rows]
    assert len(keys) == 8000 and all(r['density']=='Original' for r in rows)
    return keys, [r['status'] for r in rows], [float(r['seconds']) for r in rows]


def report():
    keys = read(MIXED, 90)[0]
    data = [read(folder, m) for folder in (MIXED, LOW) for m in MS]
    assert all(k==keys for k,_,_ in data)
    status, seconds = [np.array(v).reshape(2,len(MS),-1) for v in zip(*[r[1:] for r in data])]
    assert np.array_equal(status[0,0], status[1,0]) and np.array_equal(seconds[0,0], seconds[1,0])
    ok = status=='success'
    pct = 100*ok.mean(2)
    log = np.genfromtxt(LOW/'training.csv',names=True,delimiter=',')
    assert log['decisions'][-1]==100_000_000
    PDF.parent.mkdir(exist_ok=True,parents=True)
    colors = ['#213b52','#126bbc']
    plt.rcParams.update({'font.size':9,'text.color':colors[0],'axes.spines.right':False,
                         'axes.spines.top':False,'pdf.fonttype':42})
    pdf = PdfPages(PDF)
    def text(y,s,size=10,bold=False,x=.075):
        fig.text(x,y,s,fontsize=size,weight='bold' if bold else 'normal',linespacing=1.45)
    def page(i,title):
        nonlocal fig
        fig=plt.figure(figsize=(8.5,11))
        text(.95,'MIXED −10     /     GOAL-CONDITIONED A2C                                    SEED 0     •     32 × 128',9,True)
        text(.895,title,18,True)
        text(.035,f'ORIGINAL TRAFFIC    /    8,000 MATCHED STARTS                                                   {i}   /   3',8)
    def table(y,xs,rows,dy=.029):
        for j,row in enumerate(rows):
            for x,v in zip(xs,row):
                text(y-j*dy,str(v),9,j==0,x)
    def close():
        pdf.savefig(fig)
        plt.close(fig)
    fig=None
    page(1,'Learning rate and goal-reaching performance')
    text(.828,f'At 100M, success was {pct[0,-1]:.2f}% at the original rate and {pct[1,-1]:.2f}% at one tenth of that rate.\nThe best observed checkpoints were {MS[pct[0].argmax()]}M ({pct[0].max():.2f}%) and {MS[pct[1].argmax()]}M ({pct[1].max():.2f}%), respectively.')
    ax=fig.add_axes([.14,.59,.76,.184])
    for a,color,label in zip(pct,colors,['Original  0.0003','Reduced  0.00003']):
        ax.plot(MS,a,'o-',color=color,label=label)
    ax.set(xticks=MS,ylabel='Success (%)',xlabel='Decisions (millions)')
    ax.grid(axis='y',alpha=.2)
    ax.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,1))
    rows=[['Stage','Original','Reduced','Δ pp','Crashes','Timeouts','Δ time']]
    for j,m in enumerate(MS):
        both=ok[:,j].all(0)
        dt=(seconds[1,j]-seconds[0,j])[both].mean()
        rows.append([f'{m}M',*[f'{p:.2f}%' for p in pct[:,j]],f'{pct[1,j]-pct[0,j]:+.2f}',
                     *[' / '.join(map(str,(status[:,j]==k).sum(1))) for k in ('collision','timeout')],f'{dt:+.2f} s'])
    table(.49,[.075,.17,.293,.416,.52,.67,.82],rows,.026)
    text(.126,'Counts list original / reduced. Differences use reduced minus original. Travel time uses only paired\nsuccesses. Both runs use deterministic actions on the same 1,000 roads and eight tasks per road.',9)
    text(.074,'Both start from the same 90M weights, optimizer, random states, 32 simulator states and 28 buffered\nsteps per environment. The first update completes the original rollout with 100 additional steps.',9)
    close()
    page(2,'Which maneuvers changed at 100M?')
    text(.838,'Each row covers 1,000 starts. Gains and losses count changes in outcome at the same road and goal.')
    a,b=ok[:,-1]
    rows=[['Start → goal','90M','Original','Reduced','Gain','Loss']]
    for i,(_,origin,target,_) in enumerate(keys[:8]):
        sl=slice(i,None,8)
        rows.append([origin+' → '+target,*[f'{v[sl].mean():.1%}' for v in (ok[0,0],a,b)],
                     sum((b&~a)[sl]),sum((a&~b)[sl])])
    table(.781,[.075,.346,.462,.595,.74,.841],rows,.032)
    text(.463,'First terminal event',13,True)
    rows=[['Policy','Finish','Collision','Departure','Miss','Timeout','Time']]
    for label,i,j in [('90M',0,0),('Original',0,-1),('Reduced',1,-1)]:
        rows.append([label,*[sum(status[i,j]==k) for k in ('success','collision','departure','miss','timeout')],
                     f'{seconds[i,j,ok[i,j]].mean():.2f} s'])
    table(.418,[.075,.21,.32,.46,.603,.713,.84],rows)
    delta=(b.astype(float)-a).reshape(-1,8).mean(1)*100
    lo,hi=np.quantile(np.random.default_rng(0).choice(delta,(2000,1000)).mean(1),[.025,.975])
    text(.247,f'The paired success difference is {delta.mean():+.2f} points. The 95% road bootstrap interval is [{lo:+.2f}, {hi:+.2f}].\nResampling preserves the eight tasks per road. This interval covers scenario variability for seed 0.\nThe final column above averages successful trips separately for each policy.',9)
    text(.135,'A finish requires full containment in the requested lane and absolute heading below 5° at the first\ngoal crossing, 80–150 m downstream. The deadline is 20 seconds. Training samples empty, sparse\nand original traffic equally. Validation uses original traffic throughout.',9)
    close()
    page(3,'Reduced-rate actor updates')
    text(.831,f'{len(log):,} optimizer steps from 90M to 100M. Thin lines show individual steps. The dark line is a\n25-update rolling mean. The original run did not log these per-update measurements.')
    for i,(k,label) in enumerate([('policy_kl','KL (nats)'),('actor_update_norm','Update L2'),('actor_grad_norm','Gradient L2')]):
        ax=fig.add_axes([.16,.62-i*.193,.74,.134])
        x=log['decisions']/1e6
        v=log[k]
        ax.plot(x,v,lw=.45,color='#8fb4d5')
        ax.plot(x[24:],np.convolve(v,np.ones(25)/25,'valid'),color=colors[0],lw=1.2)
        ax.set(ylabel=label,xlim=(90,100),xticks=MS)
        ax.set_title(f'Median {np.median(v):.4g}     •     95th percentile {np.quantile(v,.95):.4g}     •     Max {v.max():.4g}',loc='left',fontsize=9)
    ax.set_xlabel('Decisions (millions)')
    text(.119,'KL compares the old policy to the updated policy on the same rollout observations. It sums over both\nGaussian controls and averages over decisions. Shared tanh and actuator scaling preserve this KL.\nThe gradient norm includes entropy before global clipping at 0.5. Update norm measures actual actor\nparameter displacement after RMSprop. Both exclude the separate critic.',9)
    close()
    pdf.close()
    print(PDF)


if __name__=='__main__':
    report()
