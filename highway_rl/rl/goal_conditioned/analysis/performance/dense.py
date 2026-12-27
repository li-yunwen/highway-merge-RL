"""Compare the dense-only policy at the 30M and 60M validation checkpoints."""
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from highway_rl.rl.goal_conditioned.config import DENSE, RESUME_M, STARTS, STATUS, TOTAL_M
from highway_rl.rendering.goal_conditioned import BLUE, RED, INK

FILE = DENSE / "goal_merge.pdf"


def report(results,pairs):
    plt.rcParams.update({'font.size':9,'text.color':INK,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.edgecolor':'#8e9caa','pdf.fonttype':42})
    pdf = PdfPages(FILE)

    def page(n,title):
        nonlocal f
        f=plt.figure(figsize=(8.3,11))
        text(.95,'HIGHWAY    /    GOAL-CONDITIONED A2C                                           SEED 0     •     FIRST CROSSING',9,BLUE)
        text(.89,title,20,INK,True)
        text(.038,f'TWO ENTRANCES    /    TWO MAIN LANES                                                        {n}    /    3',8)

    def text(y,s,size=10,color=INK,bold=False,x=.075):
        f.text(x,y,s,fontsize=size,color=color,weight='bold' if bold else 'normal',linespacing=1.5)

    def end():
        pdf.savefig(f)
        plt.close(f)

    f=None
    for n,m in enumerate((TOTAL_M, RESUME_M),1):
        rows=results[m]
        page(n,f'{m}M decisions   /   First goal crossing')
        counts=Counter(r['status'] for r in rows)
        success=counts['success']
        text(.834,f"{success:,} of {len(rows):,} trips succeeded ({success/len(rows):.2%}). "
             f"Each row uses the same {len(rows)//8:,} roads.")
        cols=[.075,.234,.35,.454,.533,.616,.706,.791,.879]
        labels=['Start','Goal','Success','Hit','Off','Miss','Time','Trip','RMS']
        for x,label in zip(cols,labels):
            text(.785,label,9,BLUE,True,x)
        for i in range(8):
            group=rows[i::8]
            c=Counter(r['status'] for r in group)
            trips=[r['seconds'] for r in group if r['status']=='success']
            slew=np.nanmean([r['slew'] for r in group])
            cells=[group[0]['origin'],group[0]['target'],f"{len(trips)/len(group):.1%}",
                   *[str(c[STATUS[k]]) for k in (1,2,4,5)],
                   f"{np.mean(trips):.2f}" if trips else '—',f'{slew:.2f}']
            for x,cell in zip(cols,cells):
                text(.748-.032*i,cell,9,x=x)
        text(.452,'Hit, Off, Miss and Time count collisions, road departures, failed crossings and timeouts.\nTrip is mean travel time in seconds on successes. RMS is mean per-trip RMS steering acceleration\n(rad/s²) across outcomes, using second differences of the realized wheel angle at 10 Hz.',9)
        if m==TOTAL_M:
            text(.396,'Can the same start lead to either target?',13,INK,True)
            text(.354,'Each pair shares the initial state, longitudinal goal and traffic draws. Only the lane command differs.')
            for x,label in zip([.075,.288,.44,.62,.79],['Start','Both','Right only','Left only','Neither']):
                text(.309,label,9,BLUE,True,x)
            for i,start in enumerate(STARTS):
                a=np.array([r['status']=='success' for r in rows[2*i::8]])
                b=np.array([r['status']=='success' for r in rows[2*i+1::8]])
                for x,cell in zip([.075,.288,.44,.62,.79],[start,sum(a&b),sum(a&~b),sum(~a&b),sum(~a&~b)]):
                    text(.274-.031*i,str(cell),9,x=x)
            failure=counts.most_common()
            failure=[(s,k) for s,k in failure if s!='success']
            change=(success-sum(r['status']=='success' for r in results[RESUME_M]))/len(rows)*100
            text(.119,f"Success changed by {change:+.2f} percentage points from {RESUME_M}M to {TOTAL_M}M.")
            if failure:
                text(.084,f"Most frequent failure category at {TOTAL_M}M — {failure[0][0]} ({failure[0][1]:,} trips).")
        else:
            log=np.genfromtxt(DENSE/'training.csv',delimiter=',',names=True)
            k=np.ceil(log['decisions']/200000).astype(int)
            total=lambda key:np.bincount(k,weights=log[key])[1:]
            denominator=sum(total(key) for key in ('success','collision','offroad','miss','timeout'))
            ax=f.add_axes((.14,.248,.77,.153))
            ax.plot(np.arange(1,len(denominator)+1)*.2,100*total('success')/denominator,color=BLUE)
            ax.axvline(RESUME_M,color=INK,ls='--')
            ax.set(xlim=(0,TOTAL_M),ylim=(0,102),ylabel='Training success (%)',xlabel='Decisions (millions)')
            ax.grid(axis='y',alpha=.25)
            text(.153,f'Training samples actions. Evaluation uses the squashed Gaussian means. The dashed line marks\nthe {RESUME_M}M restart. At the first goal crossing, Ego must be fully inside the target lane with absolute\nheading error below 5°. A miss ends the trip. Timeout is 20 s.',9)
            text(.075,'A2C used 32 × 128 ticks, two 128-unit ReLU layers, RMSprop and discount 0.99^(1/5). Per tick,\nr = −0.01 + 0.005 Δx − 0.002 a². Success adds 10, timeout costs 5 and other failures cost 10.',9)
        end()

    page(3,f'Paired commands   /   {TOTAL_M}M decisions')
    text(.833,'Blue requests the right lane. Orange requests the left. The dashed vertical line marks the goal.\nEach plot shows the vehicle reference point, with dots marking the end of each trip.')
    for i,pair in enumerate(pairs):
        row=pair[0][0]
        ax=f.add_axes((.143,.655-.173*i,.765,.123))
        ax.axvline(row['goal_x'],color=INK,ls='--',lw=1)
        for color,(r,frames) in zip((BLUE,RED),pair):
            s=frames[0]
            ax.plot(s[:,0],s[:,1],color=color,lw=1.7)
            ax.scatter(*s[-1,:2],s=15,color=color)
        ax.set(xlim=(-1,row['goal_x']+5),ylim=(-5.5,9),yticks=[-3.5,0,3.5,7],ylabel='y (m)')
        ax.grid(axis='y',alpha=.3)
        ax.set_title(f"{row['origin']}   /   Road {row['road']}     ·     Right {row['status']}     ·     Left {pair[1][0]['status']}",loc='left',fontsize=10)
    ax.set_xlabel('Longitudinal position (m)')
    text(.064,'Examples use the median combined trip time among double successes when available. Otherwise\nthey represent the most common outcome pair. The longitudinal goal is uniform from 80 to 150 m.',9)
    end()
    pdf.close()


if __name__ == "__main__":
    import torch
    from .examples import paired_examples, read_crossing

    torch.set_num_threads(1)
    results = {m: read_crossing(m) for m in (RESUME_M, TOTAL_M)}
    report(results, list(paired_examples(results[TOTAL_M])))
