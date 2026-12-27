"""Empty-road interpolation and range probes for the frozen mixed-density actor."""
import numpy as np
import torch
from highway_rl.rl.goal_conditioned.config import MIXED, STATUS, TOTAL_M, TRAIN_SEED
from highway_rl.rl.a2c.common import logits
from highway_rl.rl.a2c.end_to_end import commands
from highway_rl.rl.goal_conditioned.density import DensityGoal
from highway_rl.rl.goal_conditioned.replay import actor


@torch.inference_mode()
def drive():
    torch.set_num_threads(1)
    torch.manual_seed(TRAIN_SEED)
    net = actor(TOTAL_M, "mixed")
    goals = [(p,100) for p in np.linspace(0,1,101)] + [(1,200),(1,300)]
    tasks = torch.tensor([(0.,3.5*p,d) for p,d in goals],dtype=torch.double)
    env = DensityGoal(len(goals),'cpu',tasks=tasks,density=0)
    env.entry.fill_(100)
    env.ego[3].fill_(10)
    frames = []
    while (env.status==0).any():
        obs = env.observe()
        assert not obs[:,7:].any()
        a,r = commands(logits(net,obs)[:,:2])
        frames.append(torch.stack((*env.ego,a,r),1))
        env.advance(a.double(),r.double())
    frames.append(torch.stack((*env.ego,a*torch.nan,r*torch.nan),1))
    paths = torch.stack(frames,1).numpy()
    return [(p,d,STATUS[env.status[j].item()],paths[j,:int(env.tick[j])+1])
            for j,(p,d) in enumerate(goals)]


def report(runs):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    ink='#142e45'
    blue='#155c9d'
    plt.rcParams.update({'font.size':9,'text.color':ink,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.edgecolor':'#8796a2','pdf.fonttype':42})
    pdf=PdfPages(MIXED / 'mixed_goal_probe.pdf')
    ys=np.array([a[-1,1] for _,_,_,a in runs[:101]])
    for page in (1,2):
        first=page==1
        group=runs[:101:25] if first else runs[100:]
        colors=[blue,'#008574','#b47800','#894899','#bc3b27'] if first else [blue,'#008574','#bc3b27']
        f=plt.figure(figsize=(8.3,11))
        def text(y,s,size=10,bold=False,color=ink,x=.087):
            f.text(x,y,s,fontsize=size,color=color,weight='bold' if bold else 'normal',linespacing=1.45)
        text(.95,'MIXED A2C    /    60M IMMEDIATE                                    EMPTY ROAD      •      SEED 0',9,True,blue)
        text(.90,'Continuous lateral targets at 100 m' if first else 'Longer goals spread the lane change out',19,True)
        text(.838,('The actor learned from two lane centers. At test time, p sets the requested center to 3.5p m.\nThe five commands produced distinct lateral paths and similar speed profiles.' if first else
                   'With p = 1, the actor reached the left lane at all three distances. Training goals ranged from\n80 to 150 m. The two longer tests extend beyond that range.'))
        for j,((p,d,_,a),c) in enumerate(zip(group,colors)):
            text(.792,f'━  p = {p:g}' if first else f'━  {d} m',10,True,c,.133+j*(.16 if first else .28))
        for index,(col,label) in enumerate([(1,'Lateral y (m)'),(3,'Speed (m/s)'),(6,'Steering rate (°/s)')]):
            ax=f.add_axes((.149,.653-.154*index,.757,.117))
            if not index:
                ax.axhline(1.75,ls=':',color=ink,lw=.9)
                ax.set(yticks=[0,1.75,3.5],ylim=(-.2,3.8))
            for (p,d,_,a),c in zip(group,colors):
                values=np.degrees(a[:,col]) if col==6 else a[:,col]
                ax.plot(a[:,0],values,color=c,lw=1.5)
                if col!=6:
                    ax.scatter(a[-1,0],values[-1],color=c,s=11,zorder=4)
            ax.set(xlim=(0,103 if first else 305),ylabel=label)
            ax.grid(axis='x',color='#dce2e8',lw=.6)
            if index==2:
                ax.set_xlabel('Longitudinal position x (m)')
        cols=[.09,.214,.35,.494,.64,.78]
        head=['p','Target y','Final y','Error','Time','Initial rate'] if first else ['Goal','Divider x','Final y','Time','Final speed','Initial rate']
        for xx,lab in zip(cols,head):
            text(.278,lab,9,True,blue,xx)
        for j,(p,d,result,a) in enumerate(group):
            assert result=='success'
            y=a[-1,1]
            elapsed=(len(a)-1)/10
            initial=np.degrees(a[0,6])
            cells=([f'{p:g}',f'{3.5*p:.3f} m',f'{y:.3f} m',f'{y-3.5*p:+.3f} m',f'{elapsed:.1f} s'] if first else
                   [f'{d} m',f'{a[np.argmax(a[:,1]>=1.75),0]:.1f} m',f'{y:.3f} m',f'{elapsed:.1f} s',f'{a[-1,3]:.2f} m/s'])
            for xx,s in zip(cols,cells+[f'{initial:+.2f}°/s']):
                text(.252-j*.023,s,9,x=xx)
        if first:
            step=np.diff(ys)*1000
            text(.103,f'Across 101 targets spaced by Δp = 0.01, final y increased by {step.min():.1f}–{step.max():.1f} mm each step (ideal 35 mm).\nAll passed. Maximum absolute error was {max(abs(ys-np.linspace(0,3.5,101))):.3f} m. Intermediate targets are virtual lanes, not road markings.',9)
            text(.046,'Setup    Frozen −10 collision policy, deterministic Gaussian means at 10 Hz. Start x = y = 0, speed 10 m/s,\nzero steering and heading. Ramp end fixed at 100 m. No vehicles or inflow. Dotted line marks the divider.',8)
        else:
            text(.126,'Divider x is the first tick with y ≥ 1.75 m. The 300 m run crossed it at 69.0 m and reached\n31.37 m/s at the goal. This shows distance-sensitive steering, but no evidence of a speed target.')
            text(.05,'Success requires full containment in a 3.5 m band centered on the target and |heading| < 5° at the first\ntick reaching the requested x. Timeout is 20 s. These tests cover one initial speed and one road geometry.\nThey do not establish performance in traffic or beyond 300 m.',8)
        pdf.savefig(f)
        plt.close(f)
    pdf.close()


if __name__=='__main__':
    report(drive())
