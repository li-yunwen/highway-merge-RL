"""Compare two policies on the same 60M validation tasks across traffic densities."""
import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from ...config import DENSE, DENSITIES, MIXED, STARTS, TARGETS

INK, BLUE, RED = '#142e45', '#11619a', '#ae4624'


def compare(first, second, *, names, title, subject):
    """The second run stores the matched CSV for both policies."""
    path = second / (second.name + '.pdf')
    with (second/'matched.csv').open() as f:
        rows = list(csv.DictReader(f))
    def field(key, dtype=str):
        # density, road chunk, policy, task index within chunk
        return np.array([r[key] for r in rows], dtype=dtype).reshape(3,-1,2,80).transpose(0,2,1,3).reshape(3,2,-1)

    status = field('status')
    success = status == 'success'
    seconds = field('seconds',float)
    n = status.shape[-1]
    for key in ('origin','target','road','goal_x'):
        assert (field(key)==field(key)[0,0]).all()
    rates = 100*success.mean(2)
    diff = rates[:,1]-rates[:,0]
    stopped = field('stopped',float).mean(2)
    visible = field('visible',float).mean(2)
    path.parent.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'font.size':9,'text.color':INK,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.edgecolor':'#8796a2','pdf.fonttype':42})
    pdf = PdfPages(path)
    def text(y,s,size=10,bold=False,color=INK,x=.077):
        f.text(x,y,s,fontsize=size,color=color,weight='bold' if bold else 'normal',linespacing=1.5)
    def page(index,title):
        nonlocal f
        f=plt.figure(figsize=(8.3,11))
        text(.951,'HIGHWAY   /   TRAFFIC DENSITY                                            GOAL A2C     •     60M',9,True,BLUE)
        text(.894,title,19,True)
        text(.036,f'IMMEDIATE GOAL CROSSING     /     SEED 0                                                {index}   /   2',8)
    def table(y,cols,header,body,dy=.032):
        for j,row in enumerate([header,*body]):
            for x,s in zip(cols,row):
                text(y-j*dy,str(s),9,j==0,BLUE if j==0 else INK,x)
    def close():
        pdf.savefig(f)
        plt.close(f)
    f=None
    page(1, title)
    text(.818,f'{subject} changed success by {diff[0]:+.2f} percentage points on empty roads, {diff[1]:+.2f} on sparse\nroads and {diff[2]:+.2f} on original traffic. Each policy drove {3*n:,} matched trips.')
    text(.76,'Success and paired outcomes',13,True)
    body=[]
    rng=np.random.default_rng(0)
    for j,label in enumerate(DENSITIES):
        old,new=success[j]
        road_delta=(new.astype(float)-old).reshape(-1,8).mean(1)*100
        boot=rng.choice(road_delta,size=(2000,len(road_delta))).mean(1)
        lo,hi=np.quantile(boot,[.025,.975])
        both=old & new
        change=np.diff(seconds[j][:,both],axis=0).mean() if both.any() else np.nan
        body.append([label,*[f'{s:.2f}%' for s in rates[j]],f'{diff[j]:+.2f}',f'[{lo:+.1f}, {hi:+.1f}]',
                     sum(new&~old),sum(old&~new),f'{change:+.2f} s' if both.any() else '—'])
    table(.714,[.077,.202,.321,.43,.514,.678,.773,.844],
          ['Density',*names,'Δ pp','95% CI','Gain','Loss','Δ time'],body)
    text(.541,'Gain and loss count trips won or lost by the second policy. Time is the second policy minus the first\non joint successes. Intervals resample complete road seeds 2,000 times, keeping all eight tasks together.\nThey describe scenario variability for one training seed.',9)
    text(.493,'Failure modes',13,True)
    body=[]
    for j,label in enumerate(DENSITIES):
        for h,name in enumerate(names):
            body.append([label,name,*[sum(status[j,h]==s) for s in ('collision','departure','miss','timeout')],
                         f'{visible[j,h]:.1%}',f'{stopped[j,h]:.1%}'])
    table(.45,[.077,.195,.318,.445,.546,.636,.747,.84],
          ['Density','Policy','Collision','Off road','Miss','Timeout','Visible','Stopped'],body)
    text(.177,'Counts use the first terminal event. Visible and Stopped are mean per-trip fractions of decisions with\nat least one vehicle in the 60 m window and with Ego below 0.1 m/s, respectively.',9)
    text(.09,'Each road uses four starts and two lane commands with matched goal distances (80–150 m). At the first\ncrossing, the whole vehicle must be inside its requested lane with absolute heading below 5°. Deadline\n20 s. Both frozen actors use the squashed Gaussian means at 10 Hz.',9)
    close()
    page(2,'Which maneuvers benefit?')
    text(.842,f'Success by start and requested lane. Each cell covers {n//8:,} roads. O = {names[0]}, M = {names[1]}.')
    body=[]
    for h in range(8):
        body.append([STARTS[h//2],TARGETS[h%2],*[f'{s:.1%}' for s in success[:,:,h::8].mean(2).flatten()]])
    table(.793,[.077,.24,.345,.45,.552,.66,.769,.866],
          ['Start','Goal','Empty O','Empty M','Sparse O','Sparse M','Base O','Base M'],body,.029)
    text(.508,'Base uses the original traffic distribution. Both target commands share the same initial state and traffic.',9)
    ax=f.add_axes((.15,.258,.755,.192))
    for directory,name,color in ((first,names[0],INK),(second,names[1],BLUE)):
        log=np.genfromtxt(directory/'training.csv',delimiter=',',names=True)
        bins=np.ceil(log['decisions']/500000).astype(int)
        counts=lambda key:np.bincount(bins,weights=log[key])[1:]
        done=sum(counts(k) for k in ('success','miss','timeout','collision','offroad'))
        ax.plot(np.arange(1,len(done)+1)*.5,100*counts('success')/done,label=name,color=color)
    ax.set(xlim=(0,60),ylim=(0,103),xlabel='Training decisions (millions)',ylabel='Training success (%)')
    ax.legend(frameon=False,ncol=2,loc='lower right')
    ax.grid(axis='y',alpha=.25)
    text(.164,'Training uses sampled actions. The chart groups completed trips by 0.5M\ndecisions. Use the matched tests for direct comparisons. Both runs use 39 inputs, 2 × 128 ReLU units,\nRMSprop, 32 environments × 128 steps and immediate crossing throughout.',9)
    text(.079,'Mixed training chooses each regime with probability 1/3 per episode. Empty suppresses all traffic.\nSparse triples the original per-lane gaps, including inflow. Original uses independent 22–65 m base\nspacing per lane with a 0.65–1.35 multiplier per gap. Dynamics and action limits are shared.',9)
    close()
    pdf.close()
    print(path)


def report():
    compare(DENSE, MIXED, names=("Original", "Mixed"),
            title="Does exposure to empty roads improve control?", subject="Mixed training")


if __name__ == "__main__":
    report()
