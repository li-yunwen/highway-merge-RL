"""Report on matched dense and empty trips recorded by crossings.py."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from highway_rl.rl.goal_conditioned.config import DENSE
from highway_rl.simulation.geometry import HALF, WIDTH, OFFSET

ink,blue,rust,grey='#142e45','#11619a','#b64322','#496379'
style = {'font.size':9,'text.color':ink,'axes.labelcolor':ink,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#97aaba','pdf.fonttype':42}


def report():
    f = None
    with plt.rc_context(style), PdfPages(DENSE / 'goal_merge_audit.pdf') as pdf:
        data=dict(np.load(DENSE/'audit_60m.npz'))
        s,t,d,x,y,p,v,w=data['traffic_end'].T
        t=t.astype(int)
        a=data['traffic']
        b=data['empty']
        ss,tt,dd,xx,yy,pp,vv,ww=data['empty_end'].T
        tt=tt.astype(int)
        k=np.arange(len(s))%8
        g=(k%2)*3.5
        y0=a[:,0,1]
        z=y+OFFSET*np.sin(p)
        h=HALF*abs(np.sin(p))+WIDTH*abs(np.cos(p))
        inside=abs(z-g)+h<=1.75
        angled=abs(np.degrees(p))>=5
        miss=s==4
        short=(z-g)*np.sign(g-y0)<0
        hit=data['hits']
        i,l=hit[:,:2].astype(int).T
        dx=hit[:,3]
        assert len(set(i))==len(i)==sum(s==1)==765 and not data['other'].any()
        assert sum(miss&inside)==1 and sum(miss&~inside&short)==295
        assert sum(miss&angled)==54
        assert np.allclose(dd,d) and np.allclose(b[:,0,:5],a[:,0,:5])
        def txt(y,s,size=10,col=ink,bold=False,x=.079):
            f.text(x,y,s,fontsize=size,color=col,weight='bold' if bold else 'normal',linespacing=1.45)
        def page(n,tag,title):
            nonlocal f
            f=plt.figure(figsize=(8.3,11))
            txt(.952,'GOAL-CONDITIONED A2C     /     60M                                      '+tag,9,blue,True)
            txt(.898,title,19,ink,True)
            txt(.032,'HIGHWAY    /    SEED 0     •     IMMEDIATE CROSSING                                        '+str(n)+'    /    5',8,grey)
        def end():
            pdf.savefig(f)
            plt.close(f)
        def table(y,xs,labels,rows,dy=.032):
            for j,row in enumerate([labels,*rows]):
                for u,cell in zip(xs,row):
                    txt(y-dy*j,str(cell),9,blue if not j else ink,not j,u)
        def axes(x,y,w,h):
            ax=f.add_axes((x,y,w,h))
            ax.grid(axis='y',alpha=.22)
            return ax

        page(1,'01    /    DISTANCE','Success peaked at 100–120 m')
        txt(.829,'The 60M policy finished 6,834 of 8,000 trips (85.43%). Short goals had more lane changes\nincomplete. Longer trips had fewer misses but more collisions and timeouts.',11)
        txt(.769,'First outcome by requested distance',13,ink,True)
        rows=[]
        for lo,hi in [(80,100),(100,120),(120,150),(80,150)]:
            m=(d>=lo)&(d<hi)
            rows.append([f'{lo}–{hi} m' if lo!=80 or hi!=150 else 'All',f'{sum(m):,}',
                         *[f'{np.mean(s[m]==j):.2%}' for j in (3,1,4,2,5,)]])
        table(.727,[.079,.24,.346,.477,.61,.713,.846],['Goal','Trips','Success','Collision','Miss','Off road','Timeout'],rows)
        txt(.552,'Bands include their lower bound. Each road contributes eight trips with the same distance.\nEvery rate uses all trips in its band. A miss means reaching the line outside the requested pose.',9,grey)
        ax=axes(.145,.318,.76,.18)
        for j,lab,clr in [(1,'Collision',rust),(4,'Miss',blue),(5,'Timeout',grey)]:
            rates=[np.mean(s[(d>=lo)&(d<lo+10)]==j)*100 for lo in range(80,150,10)]
            ax.plot(np.arange(85,150,10),rates,'o-',ms=4,lw=1.5,color=clr,label=lab)
        ax.set(xlim=(80,150),xticks=np.arange(80,151,10),ylim=(0,17),xlabel='Goal distance (m)   /   10 m bins',ylabel='Trips (%)')
        ax.legend(frameon=False,ncol=3,loc='upper right',fontsize=8)
        txt(.233,'What the distance comparison establishes',12,ink,True)
        txt(.167,'Goals below 100 m account for 216 of 296 misses. On upper-ramp starts targeting the right\nlane, 134 of 262 short trips missed. Only 10 of 437 long trips in that maneuver missed.\nDifferent roads populate each band, so the rates alone cannot isolate a causal distance effect.')
        txt(.079,'Protocol    The frozen actor used its squashed Gaussian means at 10 Hz. Replays matched the archived\noutcome, duration and terminal y on all 1,000 roads × four starts × two goals. The first tick at x ≥ goal x\nrequires full containment and |heading| < 5°. The deadline is 20 s. No hold or yaw-rate test applies.',9,grey)
        end()

        page(2,'02    /    MISSED TARGETS','295 of 296 misses fell short of the lane')
        txt(.831,'Only one vehicle reached full containment and missed on heading alone. Removing the heading\ntest would therefore rescue one trip if trajectories stayed fixed.')
        table(.768,[.079,.43,.595,.775],['At the crossing','|ψ| < 5°','|ψ| ≥ 5°','Total'],
              [['Incomplete lateral move',242,53,295],['Overshot target lane',0,0,0],['Fully inside target lane',0,1,1]])
        txt(.613,'Classification uses the rotated vehicle footprint. For heading ψ, the lateral center is y + 0.1375 sin ψ\nand half-span is 2.4875 |sin ψ| + 1.05 |cos ψ| m. A near-edge violation falls short. A far-edge violation\novershoots. All missed trips required lateral motion. None crossed the target and returned.',9,grey)
        txt(.559,'Two crossings at different stages of the maneuver',12,ink,True)
        q=np.flatnonzero(miss & (k==2) & ~angled)
        j=q[np.argsort((abs(z-g)+h)[q])[len(q)//2]]
        for col,(u,label) in enumerate([(j,'Short of right lane'),(np.flatnonzero(miss&inside)[0],'Heading only')]):
            ax=axes(.139+.429*col,.331,.335,.172)
            st=a[u,:t[u]+1]
            cen=st[:,1]+OFFSET*np.sin(st[:,2])
            span=HALF*abs(np.sin(st[:,2]))+WIDTH*abs(np.cos(st[:,2]))
            ax.axhline(g[u]+1.75,color=grey,ls='--',lw=.8)
            ax.axhline(g[u]-1.75,color=grey,ls='--',lw=.8)
            ax.fill_between(st[:,0],cen-span,cen+span,color='#bed6e8')
            ax.plot(st[:,0],cen,color=blue)
            ax.axvline(d[u],color=rust,ls=':')
            ax.set_title(f'Road {u//8}   /   {label}',loc='left',fontsize=9)
            ax.set(xlabel='Position x (m)',xlim=(0,d[u]+4),ylim=(-5,9))
            if not col: ax.set_ylabel('Lateral position (m)')
        txt(.256,'Shaded span shows Ego’s lateral extent. Dashed lines bound the target lane. Red marks the goal.',9,grey)
        txt(.195,f'Road {j//8} crossed with {abs(z[j]-g[j])+h[j]-1.75:.2f} m still outside the lane and |ψ| = {abs(np.degrees(p[j])):.2f}°. Road 288 was\ninside the left lane but crossed at 5.26°. It was the only miss caused solely by heading.')
        txt(.106,'The upper-ramp → right maneuver contributed 205 misses. Of all 295 incomplete moves, 230 had\nthe body center inside the requested lane. The median footprint shortfall was 0.45 m. None of the\n295 had fully occupied the requested lane at any earlier tick.')
        end()

        page(3,'03    /    CONTACT','Rear contacts clustered near the start')
        txt(.831,'Of 765 collisions, 603 involved a vehicle ahead at contact and 162 a vehicle behind. In the\nfirst second the pattern reversed, with 97 behind and 51 ahead.')
        table(.776,[.079,.315,.464,.614,.75],['Traffic lane','Ahead','Behind','Total','Median time'],
              [['Right',275,67,342,'6.75 s'],['Left',328,95,423,'6.10 s'],['All contacts',603,162,765,'6.20 s']])
        txt(.621,'Each event involved Ego and one traffic car. The lane belongs to that car. Ahead and behind compare\nvehicle centers along x at first overlap. These labels describe position, not fault or the impact surface.\n120 cars ahead at contact began behind Ego. One contact involved a car that entered later.',9,grey)
        ax=axes(.142,.388,.755,.174)
        for sign,clr,label in [(dx>0,blue,'Ahead'),(dx<0,rust,'Behind')]:
            cnt=np.bincount((t[i[sign]]-1)//10,minlength=20)
            ax.bar(np.arange(20)+(.32 if label=='Ahead' else .68),cnt,width=.36,color=clr,label=label)
        ax.set(ylabel='Collisions',xlabel='Time since start (s)',xlim=(0,20),xticks=np.arange(0,21,2))
        ax.legend(frameon=False,ncol=2)
        txt(.3,'Vehicle position at contact',12,ink,True)
        table(.252,[.079,.50,.637,.766],['Ego footprint','Ahead','Behind','Total'],
              [['Straddling lane boundary',280,65,345],['Fully in target lane',282,48,330],['Fully in other main lane',41,49,90]],.029)
        txt(.132,'Of 765 impacts, 589 occurred in the requested lane and 176 in the other main lane.',9)
        txt(.070,'42 collisions occurred on the first tick. All 42 were main-lane starts with just 0.001–0.47 m of initial\nbumper clearance. Overlap rejection allows these close starts. After 10 s, 207 of 209 contacts involved\na car ahead. Lane occupancy alone does not establish whether the maneuver was complete.',9,grey)
        end()
        page(4,'04    /    EMPTY ROADS','Without traffic, only 15.23% succeeded')
        txt(.831,'Removing both traffic streams and disabling inflow reduced successes from 6,834 to 1,218.\nThe same 8,000 starts retained their speed, heading, steering, ramp length and goal distance.')
        labels=['Lower → right','Lower → left','Upper → right','Upper → left','Right → right','Right → left','Left → right','Left → left']
        rows=[]
        for j in range(8):
            m=k==j
            rows.append([labels[j],f'{np.mean(s[m]==3):.1%}',f'{np.mean(ss[m]==3):.1%}',
                         *[sum(ss[m]==r) for r in (2,4,5)],sum((ss[m]==5)&(vv[m]<.1))])
        table(.773,[.079,.29,.419,.54,.635,.73,.855],['Task','Traffic','Empty','Off','Miss','Timeout','Slow'],rows,.029)
        txt(.483,'Traffic and Empty are success rates. Remaining columns count empty-road failures per 1,000 starts.\nSlow is the subset of timeouts with terminal speed below 0.1 m/s.',9,grey)
        txt(.432,'Direction still matters under reflection',13,ink,True)
        pairs=[(0,3),(1,2),(4,7),(5,6)]
        rows=[]
        for u,r in pairs:
            aa=np.flatnonzero(k==u)
            bb=np.flatnonzero(k==r)
            assert np.array_equal(dd[aa],dd[bb]) and np.array_equal(b[aa,0,3],b[bb,0,3])
            n=np.minimum(50,np.minimum(tt[aa],tt[bb]))
            mask=np.arange(1,51)[None,:]<=n[:,None]
            delta_y=(abs(b[aa,1:51,1]+b[bb,1:51,1]-3.5)*mask).sum(1)/n
            rate=np.degrees((abs(b[aa,1:51,6]+b[bb,1:51,6])*mask).sum(1)/n)
            rows.append([labels[u],labels[r],f'{delta_y.mean():.2f} m',f'{rate.mean():.2f}°/s',
                         f'{np.mean(np.degrees(b[aa,1,6])):+.2f} / {np.mean(np.degrees(b[bb,1,6])):+.2f}'])
        table(.387,[.079,.273,.462,.594,.713],['Start A','Mirror B','Δ position','Δ rate','First rate A / B'],rows,.031)
        txt(.19,'Each row compares 1,000 mirrored pairs. Errors average |yA + yB − 3.5| and |rateA + rateB| over the\nfirst 5 s or until either trip ends, then equally across pairs. First rates are raw command means (°/s).\nPerfect reflection would produce zero error and opposite first commands.',9,grey)
        txt(.1,'None of the 4,000 pairs succeeded in both directions. Of 5,911 timeouts, 4,045 ended below\n0.1 m/s. Empty-road failure combines lateral asymmetry and loss of forward speed. The comparison\ndoes not identify why the policy depends on traffic observations.')
        end()

        page(5,'05    /    PAIRED TRAJECTORIES','Mirrored commands on the same road')
        txt(.83,'The orange run is reflected into the blue run’s coordinates. The two traces would coincide for\na symmetric policy. Both examples compare one success with one timeout.')
        for row,(seed,u,r) in enumerate([(746,1,2),(607,5,6)]):
            j=seed*8+u
            m=seed*8+r
            assert ss[j]==3 and ss[m]==5
            height=.76-.32*row
            txt(height,f'Road {seed}    /    {labels[u]} vs. {labels[r]}',12,ink,True)
            txt(height-.032,f'Goal {d[j]:.1f} m    ·    Initial speed {b[j,0,3]:.1f} m/s    ·    Blue finishes at {tt[j]/10:.1f} s    ·    Orange times out at x = {xx[m]:.1f} m',9,grey)
            for col in range(2):
                ax=axes(.144+.445*col,height-.225,.305,.162)
                for idx,color in [(j,blue),(m,rust)]:
                    path=b[idx,:tt[idx]+1]
                    if col==0:
                        ax.plot(path[:,0],path[:,1] if idx==j else 3.5-path[:,1],color=color,lw=1.6)
                        ax.scatter(path[-1,0],path[-1,1] if idx==j else 3.5-path[-1,1],s=17,color=color)
                    else:
                        ax.plot(np.arange(50)*.1,np.degrees(path[1:51,6])*(1 if idx==j else -1),color=color,lw=1.1)
                if col==0:
                    ax.axhline(3.5,ls='--',lw=.9,color=grey)
                    ax.axvline(d[j],ls=':',lw=.9,color=grey)
                    ax.set(xlabel='Longitudinal position (m)',ylabel='Lateral position (m)',xlim=(-1,d[j]+5))
                else:
                    ax.set(xlabel='Time (s)',ylabel='Steering rate (°/s)',xlim=(0,5))
        txt(.126,'The left plots show full paths. Dots mark termination. The dashed line is the target center and the\ndotted line marks the goal. Right plots show commanded steering rate at 10 Hz. Examples have\nnear-median five-second mirror errors among their task groups.',9,grey)
        txt(.066,'The steering commands differ from the first tick. Identical starting speeds and symmetric\nroad geometry do not yield reflected behavior from this checkpoint.',10)
        end()


if __name__ == "__main__":
    report()
