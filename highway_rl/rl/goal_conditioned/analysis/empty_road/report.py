"""Compare the 60M replays from crossings.py and interventions.py."""
from math import comb

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from highway_rl.rl.goal_conditioned.config import DENSE
from .interventions import POSITIONS

ink,blue,rust,grey='#142e45','#11619a','#b64322','#496379'
style = {'font.size':9,'text.color':ink,'axes.labelcolor':ink,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#97aaba','pdf.fonttype':42}


def report():
    f = None
    with plt.rc_context(style), PdfPages(DENSE / 'empty_road_audit.pdf') as pdf:
        def txt(y,s,size=10,col=ink,bold=False,x=.079):
            f.text(x,y,s,fontsize=size,color=col,weight='bold' if bold else 'normal',linespacing=1.45)
        def page(n,tag,title):
            nonlocal f
            f=plt.figure(figsize=(8.3,11))
            txt(.952,'GOAL-CONDITIONED A2C     /     60M                                      '+tag,9,blue,True)
            txt(.898,title,19,ink,True)
            txt(.032,'HIGHWAY    /    FROZEN POLICY     •     SEED 0                                              '+str(n)+'    /    5',8,grey)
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

        P=np.load(DENSE/'empty_probes.npz')
        sub=P['subset']
        fields=P['field']
        drives=np.load(DENSE/'empty_drives.npz')
        ends = drives['ends']
        with np.load(DENSE / 'audit_60m.npz') as baseline:
            np.testing.assert_array_equal(ends[0], baseline['empty_end'])
            normal = baseline['traffic_end'][:, 0]
        s,t,goal,x,y,psi,v,w=ends.transpose(2,0,1)
        q=drives['tracks']
        visible=np.where(np.arange(1,201)<=t[:,:,None],q[:,:,1:,5],0).sum(2)/t
        ablated=np.load(DENSE/'without_lateral_velocity.npy')[:,0]
        def outcomes(name,status):
            return [name,f'{np.mean(status==3):.2%}',*[f'{sum(status==i):,}' for i in (1,2,4,5)]]

        page(1,'01    /    DIAGNOSIS','An empty road changes the control signal')
        txt(.826,'When all four vehicle blocks vanished, the actor usually braked. It also lost repeated copies\nof its own lateral velocity. A single car 50 m behind in the right lane restored 99.45% success.')
        txt(.769,'Same 8,000 tasks, different traffic inputs',13,ink,True)
        table(.726,[.079,.39,.51,.628,.743,.848],['Condition','Success','Collision','Off road','Miss','Timeout'],
              [outcomes(k,a) for k,a in [('Normal traffic',normal),('Empty',s[0]),('Right lane · behind',s[4]),('Normal · lateral speed zero',ablated)]])
        txt(.531,'Each condition uses 1,000 road seeds × four starts × two goals. The deterministic 60M actor controls\nacceleration and steering rate at 10 Hz. At first crossing, the full car must occupy the target lane with\n|heading| < 5°. A trip times out at 20 s. The last row masks one field in every vehicle observation.',9,grey)
        txt(.47,'What the actor saw during training',13,ink,True)
        counts=np.bincount(P['count'].astype(int))
        table(.426,[.079,.355,.48,.607,.733,.855],['Occupied vehicle blocks','0','1','2','3','4'],
             [['Decisions',*[f'{n:,}' for n in counts]],['Share',*[f'{n/len(P["count"]):.3%}' for n in counts]]])
        txt(.272,'The 60 checkpoints retained 118,400 decisions in partial rollout buffers, about 0.20% of training.\nAll 16 empty observations came from the 34M buffer. Three or four slots were filled 96.33% of\nthe time. These archived samples are clustered in time and do not give a full training census.')
        txt(.219,'Simulator check',12,ink,True)
        txt(.131,f'For 80 matched starts, I replayed identical commands in normal and empty environments. Across\n{int(P["checked"]):,} jointly live ticks, all five Ego state variables matched exactly. Zeroing the 32 traffic inputs\nproduced exactly the empty-road observation, including the same seven Ego and goal values.\nBoth inputs yielded identical actuator commands. All 8,000 empty endpoints also matched.')
        txt(.071,'Traffic removal disabled inflow and set active counts to zero. The bicycle integrator, actuator scaling,\nroad boundaries and goal checks were unchanged. The simulator still checked for road departures.',9,grey)
        end()

        page(2,'02    /    MASKING','Removing all four blocks reverses acceleration')
        txt(.828,'I held Ego and goal features fixed in 76,752 archived states with all slots occupied. The frozen\nactor saw every subset of the four blocks. A removed block became eight zeros.')
        rows=[]
        for n in range(4,-1,-1):
            values=np.stack([r for j,r in enumerate(sub) if j.bit_count()==n])
            da,dr=np.abs(values-sub[-1]).mean((0,1))
            rows.append([n,len(values),f'{values[:,:,0].mean():+.2f}',f'{np.mean(values[:,:,0]<0):.1%}',
                         f'{da:.2f}',f'{dr:.2f}',f'{np.mean(values[:,:,1]*sub[-1,:,1]<0):.1%}'])
        table(.758,[.079,.18,.282,.416,.55,.665,.785],['Visible','Masks','Mean a','Braking','|Δa|','|Δrate|','Rate flips'],rows)
        txt(.535,'All subsets at each count receive equal weight. Absolute changes and steering sign reversals compare\nwith the same unmasked state. Acceleration is in m/s² and steering rate in degrees/s. Braking means a < 0.',9,grey)
        txt(.463,'One missing vehicle at a time',13,ink,True)
        rows=[]
        for j,name in enumerate(POSITIONS):
            change=sub[15-2**j]-sub[-1]
            rows.append([name,*[f'{v:+.2f}' for v in change.mean(0)],*[f'{v:.2f}' for v in abs(change).mean(0)]])
        table(.42,[.079,.327,.485,.653,.785],['Block removed','Mean Δa','Mean Δrate','|Δa|','|Δrate|'],rows)
        txt(.221,'Deleting the left-front vehicle increased acceleration by 1.31 m/s² on average. Deleting the\nleft-rear vehicle reduced it by 1.08 m/s². Front and rear cues act differently. The response to\nremoving every block cannot be inferred by summing the four individual changes.')
        txt(.128,'With no traffic inputs, the actor requested braking on 97.9% of these states, versus 34.1% with\nall vehicles visible. The mean command fell from +0.45 to −0.90 m/s². These are single-step\ninterventions on the same states, so different driving histories cannot explain the change.')
        end()

        page(3,'03    /    FEATURES','Steering depends on Ego motion in traffic slots')
        txt(.822,'Every occupied block contains the same lateral-speed term, Vᵧ / 10. When no vehicle is visible,\nall copies become zero. Ego speed, heading and wheel angle still appear in the first seven inputs.')
        txt(.76,'Sensitivity to individual fields',13,ink,True)
        names=['Presence, length, width','Longitudinal offset','Lateral offset','Relative forward speed','Ego lateral speed','Ego heading copy']
        rows=[]
        for j,name in enumerate(names):
            delta=fields[63-2**j]-fields[63]
            # Exact Shapley contributions, averaging all orders of restoring field groups.
            phi=sum((fields[m+2**j]-fields[m])/(6*comb(5,m.bit_count())) for m in range(64) if not m&(1<<j))
            rows.append([name,*[f'{n:.2f}' for n in [*abs(delta).mean(0),*abs(phi).mean(0)]]])
        table(.713,[.079,.392,.536,.681,.808],['Zeroed field group','|Δa|','|Δrate|','Order |a|','Order |rate|'],rows,.031)
        txt(.437,'Each field group was zeroed across all four blocks on the same 76,752 observations. The last two\ncolumns average each group’s contribution across every restoration order, then take its mean absolute\nmagnitude (Shapley attribution over 64 subsets). Units are m/s² and degrees/s. Vehicle dimensions are\nconstant, so they are grouped with presence. Partial masks can create physically unusual inputs.',9,grey)
        txt(.384,'Lateral feedback in opposite directions',12,ink,True)
        txt(.313,'When Vᵧ exceeded +0.5 m/s, deleting its copies increased the mean steering command by\n13.36°/s. Below −0.5 m/s it reduced the command by 13.57°/s. The intact actor steered\nmore strongly against existing lateral motion in both groups.')
        txt(.251,'Closed-loop check on the original traffic',12,ink,True)
        txt(.176,'Keeping traffic present and masking only the lateral-speed copies reduced success to 20.05%.\nDepartures rose from 19 to 3,180. Yet only 52 trips timed out, versus 5,911 on empty roads.\nRemoving this feedback disrupts control but does not reproduce the empty-road stopping pattern.')
        txt(.079,'The largest forward-control effects came from longitudinal offset and relative forward speed.\nThe experiment identifies dependence on these inputs. It does not establish that the actor learned\nan explicit rule for yielding, following or estimating speed.',9,grey)
        end()

        page(4,'04    /    SINGLE CAR','A rear vehicle restored most successful trips')
        txt(.824,'Each vehicle began 50 m ahead or behind and maintained Ego’s initial speed. Ego remained free\nto change speed. Collision checks and the 60 m observation radius stayed active. Inflow was off.')
        rows=[]
        for j,name in enumerate(['Empty',*POSITIONS]):
            rows.append([name,f'{np.mean(s[j]==3):.2%}',*[f'{np.mean(s[j,r::2]==3):.2%}' for r in (0,1)],
                         f'{sum((s[j]==3)&(s[0]!=3)):,}',sum((s[j]!=3)&(s[0]==3)),f'{visible[j].mean():.1%}'])
        table(.757,[.079,.273,.395,.516,.622,.731,.818],['Position','Overall','Right','Left','Gained','Lost','Visible'],rows)
        txt(.54,'Right and Left are goal-specific success rates over 4,000 trips each. Gained and Lost compare with\nthe same empty starts. Visible is the mean per-trip fraction of decisions seeing the car. There were no\ncollisions in any of the four one-car tests.',9,grey)
        txt(.48,'Successful trips by start and requested lane',13,ink,True)
        labels=['Lower → right','Lower → left','Upper → right','Upper → left','Right → right','Right → left','Left → right','Left → left']
        table(.433,[.079,.303,.425,.562,.702,.833],['Task','Empty','Left +','Left −','Right +','Right −'],
              [[labels[j],*[f'{sum(v[j::8]==3):,}' for v in s]] for j in range(8)],.029)
        txt(.14,'Each cell counts successes out of 1,000. Plus means ahead and minus means behind.',9,grey)
        txt(.073,'With a right-rear car, every failure was a timeout. With a left-rear car, all 172 failures were\nmissed crossings. Front cars could move out of view as Ego slowed, so these tests combine\nposition and exposure duration. A high success rate alone does not demonstrate normal driving.',9)
        end()

        page(5,'05    /    TRAJECTORIES','One road, one goal, three traffic conditions')
        txt(.825,'Road 813 starts in the left lane at 8.45 m/s and requests the right lane at 115.02 m. The same\ncar is placed ahead or behind in the right lane. The rear car rescued a timeout.')
        u=813*8+6
        for index,(column,label) in enumerate([(1,'Lateral position (m)'),(2,'Speed (m/s)'),(3,'Acceleration (m/s²)'),(4,'Steering rate (°/s)')]):
            ax=axes(.143+.43*(index%2),.542-.265*(index//2),.326,.197)
            for j,col,label2 in [(0,grey,'Empty'),(3,rust,'Ahead'),(4,blue,'Behind')]:
                start=int(column>=3)
                tr=q[j,u,start:int(t[j,u])+1]
                times=(np.arange(len(tr)))/10
                value=tr[:,column] if column!=4 else np.degrees(tr[:,column])
                ax.plot(times,value,color=col,lw=1.35,label=label2)
            ax.set_title(label,loc='left',fontsize=10)
            ax.set(xlim=(0,20),xlabel='Time (s)')
            if index==0:
                ax.axhline(0,color=ink,ls=':',lw=1)
                f.legend(*ax.get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.785),ncol=3,frameon=False)
        txt(.169,'Empty    Ego stopped after travelling 31.0 m. It timed out between lane centers.\nAhead    The car left view after 7.4 s. Ego timed out after travelling 67.6 m.\nBehind    The car stayed visible and Ego crossed in the right lane at 14.9 s.')
        txt(.068,'Conclusion    The empty input was rare in training. It changes both forward commands and lateral\nfeedback in the frozen network. Restoring one vehicle can reverse the failures even when matched\ninitial speeds give no initial closing motion. These findings apply to this checkpoint and road distribution.',9,grey)
        end()


if __name__ == "__main__":
    report()
