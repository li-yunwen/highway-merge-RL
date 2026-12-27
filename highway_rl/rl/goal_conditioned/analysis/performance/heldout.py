"""Independent road comparison for the frozen 94M checkpoint."""
import numpy as np
import matplotlib.pyplot as plt
from highway_rl.rl.goal_conditioned.config import (
    DENSITIES, HELDOUT, MIXED, SELECTED_M, TRAFFIC, VALIDATION, mixed_dense_table,
)
from matplotlib.backends.backend_pdf import PdfPages

DEST = MIXED / f"heldout_{SELECTED_M}m"

PDF=DEST / 'mixed_94m_heldout.pdf'
INK,BLUE,ORANGE='#172d43','#1068ab','#b3461c'


def report():
    val, test = [np.genfromtxt(mixed_dense_table(SELECTED_M, split), names=True,
                               delimiter=',', dtype=None, encoding='utf8')
                 for split in ('validation', 'heldout')]
    test = test[test['density'] == DENSITIES[TRAFFIC.index('dense')]]
    for seeds,a in [(VALIDATION,val),(HELDOUT,test)]:
        assert np.array_equal(a['road'],np.repeat(np.asarray(seeds),8))
        assert np.all(np.ptp(a['goal_x'].reshape(-1,8),axis=1)==0)
    def success(a):
        return a['status']=='success'
    def time(a):
        return a['seconds'][success(a)].mean()
    def rate(a):
        return success(a).mean()*100
    rng=np.random.default_rng(94)
    def boot(a):
        scores=success(a).reshape(-1,8).mean(1)*100
        return rng.choice(scores,(5000,len(scores))).mean(1)
    ci=np.quantile(boot(test)-boot(val),[.025,.975])
    delta=rate(test)-rate(val)
    print('Success difference',delta,'CI',ci)
    plt.rcParams.update({'font.size':9,'text.color':INK,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.edgecolor':'#8b9aa3','pdf.fonttype':42})
    def text(y,s,size=10,bold=False,x=.072):
        f.text(x,y,s,fontsize=size,weight='bold' if bold else 'normal',linespacing=1.45)
    def page(n,title):
        nonlocal f
        f=plt.figure(figsize=(8.5,11))
        text(.952,'HIGHWAY MERGING     /     MIXED −10                                  FROZEN 94M     •     ORIGINAL LR',9,True)
        text(.898,title,18,True)
        text(.034,f'ORIGINAL TRAFFIC     /     IMMEDIATE CROSSING                                                {n}   /   2',8)
    def table(y,xs,rows,dy=.032):
        for j,row in enumerate(rows):
            print(*row)
            for x,s in zip(xs,row):
                text(y-j*dy,str(s),9,j==0,x)
    def close():
        pdf.savefig(f)
        plt.close(f)
    f=None
    with PdfPages(PDF) as pdf:
        page(1,'Does the 94M policy generalize to new roads?')
        text(.828,f'Held-out success was {rate(test):.2f}% versus {rate(val):.2f}% on validation roads. The difference was {delta:+.2f} percentage\npoints (95% road bootstrap interval {ci[0]:+.2f} to {ci[1]:+.2f}). We found no clear loss of success on new roads.')
        rows=[['Roads','Finishes','Crashes','Off road','Misses','Timeouts','Time']]
        for key,a in [('Validation',val),('Held out',test)]:
            rows.append([key,*[sum(a['status']==s) for s in ('success','collision','departure','miss','timeout')],f'{time(a):.2f} s'])
        table(.766,[.072,.22,.35,.48,.60,.71,.855],rows)
        text(.649,'Each set uses 1,000 original-density roads × eight tasks. Counts use the first terminal event. Time runs\nfrom initialization to the first goal crossing and averages successful trips only.',9)
        text(.592,'Success and travel time by maneuver',13,True)
        rows=[['Start → goal','Validation','Held out','Δ points','Val time','Test time']]
        for i in range(8):
            a,b=val[i::8],test[i::8]
            rows.append([a['origin'][0]+' → '+a['target'][0],f'{rate(a):.1f}%',f'{rate(b):.1f}%',
                         f'{rate(b)-rate(a):+.1f}',f'{time(a):.2f} s',f'{time(b):.2f} s'])
        table(.543,[.072,.331,.468,.59,.714,.843],rows,.029)
        text(.256,'Evaluation protocol',12,True)
        text(.183,'We froze the original-rate (0.0003) Mixed −10 A2C policy selected on seeds 0–999. Replaying those\nseeds reproduced every archived outcome, time and final x position. Seeds 1000–1999 use fresh\ntraffic and goal draws. Each road shares one 80–150 m goal distance across its eight tasks.',9)
        text(.089,'The actor uses deterministic Gaussian means at 10 Hz. The whole vehicle must occupy the target lane\nwith heading error below 5° at the first crossing. The deadline is 20 s. We independently resampled\nwhole roads 5,000 times per set. The interval reflects road variability for this selected policy only.',9)
        close()
        page(2,'Paired trajectories on held-out roads')
        text(.826,'Each row compares two target commands from identical initial conditions. Blue requests the right lane\n(y = 0 m), orange the left (3.5 m). Dots mark termination. The vertical dotted line marks the goal.',9.5)
        with np.load(DEST/'dense.npz') as tracks:
            for j,(origin,outcome) in enumerate([(0,'success'),(1,'success'),(None,'collision'),(None,'timeout')]):
                candidates=np.arange(2*origin,8000,8) if origin is not None else np.arange(0,8000,2)
                pair=test['status'].reshape(-1,2)[candidates//2]
                take=(pair==outcome).any(1)&(pair=='success').any(1) if origin is None else (pair=='success').all(1)
                ids=candidates[take]
                duration=test['seconds'][ids]+test['seconds'][ids+1]
                i=ids[np.abs(duration-np.median(duration)).argmin()]
                a,b=test[i:i+2]
                print('example',a,b)
                y=.668-.165*j
                text(y+.107,f"Seed {a['road']}   /   {a['origin']}     •     Right {a['status']} ({a['seconds']:.1f} s)     •     Left {b['status']} ({b['seconds']:.1f} s)",9,True)
                for col in range(2):
                    ax=f.add_axes([.133+.442*col,y,.339,.092])
                    for k,color in [(i,BLUE),(i+1,ORANGE)]:
                        x,pos,_,speed,_=tracks[str(k)].T
                        v=pos if col==0 else speed
                        ax.plot(x,v,color=color,lw=1.35)
                        ax.plot(x[-1],v[-1],'o',color=color,ms=3)
                    ax.axvline(a['goal_x'],color=INK,ls=':',lw=1)
                    ax.set_xlim(0,a['goal_x']+5)
                    if col==0:
                        ax.set(ylim=(-5,8),yticks=[-3.5,0,3.5,7],ylabel='y (m)')
                    else:
                        ax.set_ylabel('Speed (m/s)')
                        ax.set_ylim(bottom=0)
                    ax.grid(axis='y',alpha=.3)
                    ax.tick_params(labelsize=7)
                    if j==3:
                        ax.set_xlabel('Longitudinal position (m)')
        text(.076,'The first two pairs reached both goals. The remaining pairs contrast a finish with a collision or timeout.\nEach example is nearest the median combined trip time within its group. Traffic reacts to Ego.',9)
        close()
    print(PDF)


if __name__=='__main__':
    report()
