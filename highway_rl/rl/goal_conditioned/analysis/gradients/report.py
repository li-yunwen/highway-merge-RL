"""Cross-batch gradient alignment and independent RMSprop step tests."""
from highway_rl.rl.goal_conditioned.config import GRADIENTS as D, GRADIENT_STAGES as stages
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import csv
labels=['Lo-R','Lo-L','Up-R','Up-L','R-R','R-L','L-R','L-L']
names=['actor','critic']


def interval(x):
    return x.mean(0),1.98*x.std(0,ddof=1)/np.sqrt(len(x))


def compute():
    matrices={}
    rows=[]
    for m in stages:
        with np.load(D/f'{m}.npz') as data:
            count=data['count']
            assert count.sum()==524288
            for h,name in enumerate(names):
                g=data[name].astype(float)
                step=data[name+'_step'].astype(float)
                first=data[name+'_first'].astype(float)
                # Decision-weighted task gradients, scaled to a common mean count per task.
                g*=count[:,:,None]/count.mean(0)[None,:,None]
                n=len(g)
                avg=g.mean(0)
                unit=avg/np.linalg.norm(avg,axis=1,keepdims=True)
                cosine=unit@unit.T
                # Unbiased off-batch dot product. Delete-one jackknife for its uncertainty.
                own=g@g.transpose(0,2,1)
                cross=g@avg.T
                pair=(n*cross-own)/(n-1)
                dot=pair.mean(0)
                loo=(n*dot-pair-pair.transpose(0,2,1))/(n-2)
                se=loo.std(0)*np.sqrt(n-1)
                z=dot/se
                halves=g.reshape(2,n//2,8,-1).mean(1)
                a,b=halves/np.linalg.norm(halves,axis=2,keepdims=True)
                rel=(a*b).sum(1)
                matrices[m,name]=cosine,z,rel
                np.savetxt(D/f'{m}_{name}.csv',cosine,delimiter=',',header=','.join(labels),comments='')
                print(m,name,'neg / robust',np.triu(cosine<0,1).sum(),np.triu(z< -3.76,1).sum(),'split',rel.round(2))
                # Pair each update with all 127 other gradient batches.
                all_steps=g@step.mean(0)
                same=(g@step[...,None]).squeeze(-1)
                forward=(n*all_steps-same)/(n-1)
                backward=(n*(step@avg.T)-same)/(n-1)
                effect=forward.mean(0)
                uncertainty=((n*effect-forward-backward)/(n-2)).std(0)*np.sqrt(n-1)*1.98
                linear,err=interval(g@first)
                finite,ferr=interval(data['finite'][:,h]*count/count.mean(0))
                for k in range(8):
                    rows.append(dict(m=m,component=name,task=labels[k],samples=count[:,k].sum(),split=rel[k],
                                     linear=linear[k],linear_ci=err[k],finite=finite[k],finite_ci=ferr[k],
                                     repeated=effect[k],repeated_ci=uncertainty[k]))
                print('upper ×1000',*[v[2:4].__mul__(1000).round(3) for v in (linear,err,finite,ferr,effect,uncertainty)])
    with (D/'steps.csv').open('w') as f:
        writer=csv.DictWriter(f,rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return matrices,rows


def paired():
    output=[]
    for m in stages:
        x=np.load(D/f'upper_{m}.npy')
        for i in range(2):
            ret,status,ticks=x[:,i::2].transpose(2,0,1)
            ok=status==3
            diff,ci=interval(100.*ok[1]-100.*ok[0])
            dr,cr=interval(ret[1]-ret[0])
            output.append([m,labels[2+i],ok[0].mean()*100,ok[1].mean()*100,diff,ci,dr,cr])
    with (D/'driving.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['million','task','before_pct','after_pct','change_pp','ci_half','return_change','ci_half'])
        w.writerows(output)
    return output


def report():
    mats,results=compute()
    driving=paired()
    plt.rcParams.update({'font.size':9,'text.color':'#172d43','pdf.fonttype':42})
    pdf=PdfPages(D / 'mixed_gradients.pdf')
    def text(y,s,size=10,bold=False,x=.064):
        f.text(x,y,s,fontsize=size,weight='bold' if bold else 'normal',linespacing=1.43)
    def page(n,title):
        nonlocal f
        f=plt.figure(figsize=(8.5,11))
        text(.95,'MIXED −10    /    GOAL-CONDITIONED A2C                                    GRADIENT DIAGNOSTICS',9,True)
        text(.9,title,18,True)
        text(.034,f'SEED 0     /     IMMEDIATE CROSSING                                                                   {n}   /   5',8)
    def table(y,xs,rows,dy=.029):
        for j,row in enumerate(rows):
            for x,val in zip(xs,row):
                text(y-j*dy,str(val),9,j==0,x)
    def close():
        pdf.savefig(f)
        plt.close(f)
    f=None
    page(1,'Do updates hurt upper-ramp driving?')
    text(.828,'The replayed 90M and 95M steps showed no clear decline in upper-ramp success. One hypothetical\nstep at 100M reduced success by 7.28 points toward the right and 5.10 toward the left.')
    text(.769,'One replayed update on fresh original-density roads',12,True)
    table(.72,[.064,.165,.28,.407,.54,.748],[['Stage','Task','Before','After','Δ success (pp)','Δ return']]+[
        [f'{m}M',l,f'{a:.2f}%',f'{b:.2f}%',f'{d:+.2f} ± {c:.2f}',f'{r:+.3f} ± {h:.3f}']
        for m,l,a,b,d,c,r,h in driving])
    text(.35,'Up-R starts on the upper ramp and targets the right lane. Up-L targets the left. Each row uses\n8,192 paired stochastic trips with shared road draws, IDM randomness and Gaussian noise. Return\nuses discounted environment rewards through termination. Intervals are pointwise 95% half-widths.',9)
    text(.274,'Which steps are historical?',12,True)
    text(.201,'For 60M, 80M, 90M and 95M, the next update was reconstructed from the archived model, RMSprop\nstate, random states, environment and partial rollout. Training metrics matched within tolerance.\n100M is a hypothetical next update because training ended there.',9)
    text(.114,'These stochastic tests differ from the deterministic validation set. They isolate a single step at each\ncheckpoint. They cannot establish the cumulative cause of the 90M–100M decline. Negative pairwise\ncosines alone do not demonstrate persistent interference.',9)
    close()
    for pg,name in enumerate(names,2):
        page(pg,name.title()+'   /   Task gradient cosine similarity')
        text(.846,'Lo and Up denote ramps. R and L denote main lanes. The suffix is the target lane.\nBlue means alignment and red means opposition. Each matrix pools 128 on-policy batches.',9)
        for idx,m in enumerate(stages):
            x=.104+.468*(idx%2)
            y=.608-.262*(idx//2)
            ax=f.add_axes([x,y,.283,.219])
            c,z,rel=mats[m,name]
            im=ax.imshow(c,vmin=-1,vmax=1,cmap='RdBu')
            ax.set(xticks=range(8),yticks=range(8),xticklabels=labels,yticklabels=labels)
            ax.tick_params(length=0,labelsize=6.6,pad=2)
            ax.set_title(f'{m}M',loc='left',size=10)
            for i in range(8):
                for j in range(8):
                    ax.text(j,i,f'{c[i,j]:.2f}',
                            ha='center',va='center',fontsize=6.1,color='white' if abs(c[i,j])>.57 else 'black')
        f.colorbar(im,cax=f.add_axes([.55,.246,.33,.012]),orientation='horizontal')
        text(.154,'A negative cell can arise from sampling noise.\nPage 4 checks signs across separate batches.\nThe diagonal is one by construction.',9,x=.54)
        close()
    page(4,'How repeatable are the gradients?')
    text(.824,'Each row compares the two halves of the data, 64 batches per half. A split-half cosine near zero\nmeans the estimated direction is poorly resolved. Negative values indicate disagreement.')
    for j,name in enumerate(names):
        text(.765-.268*j,name.title()+'   /   Split-half cosine by task',12,True)
        table(.72-.268*j,[.064]+[.161+.082*i for i in range(8)]+[.824],[['Stage',*labels,'Neg / clear']]+[
            [f'{m}M',*[f'{v:.2f}' for v in rel],f'{np.triu(c<0,1).sum()} / {np.triu(z< -3.76,1).sum()}']
            for m in stages for c,z,rel in [mats[m,name]]])
    text(.226,'Neg counts negative off-diagonal pairs out of 28. Clear counts negative cross-batch dot products\nmore than 3.76 jackknife standard errors below zero. This conservative normal approximation screens\n280 comparisons. No pair cleared the threshold. Weak split-half agreement limits sensitivity.',9)
    text(.116,'We drew mixed-density traffic and tracked the start lane through asynchronous resets. Each of 128\nbatches per stage used 32 environments × 128 ticks after 256 warm-up ticks. All eight tasks contributed\nto each checkpoint. Means weight decisions. Cross-batch tests exclude same-batch products to avoid\nshared normalization noise. The two networks have separate parameters.',9)
    close()
    page(5,'Upper-ramp loss changes under RMSprop')
    text(.837,'Positive values indicate higher loss. Linear is the task gradient dotted with the replayed step.\nFinite recomputes the loss after that step. Repeated averages independent update directions.')
    for j,name in enumerate(names):
        text(.789-.321*j,name.title(),12,True)
        body=[['Stage','Task','Linear','Finite','Repeated']]
        for row in results:
            if row['component']==name and row['task'].startswith('Up'):
                body.append([str(row['m'])+'M',row['task'],*[f"{1000*row[k]:+.2f} ± {1000*row[k+'_ci']:.2f}" for k in ('linear','finite','repeated')]])
        table(.754-.321*j,[.064,.165,.285,.491,.708],body,.023)
    text(.101,'Units are 0.001 loss with pointwise 95% half-widths. Repeated pairs each of 128 RMSprop steps with\nthe other 127 batches and uses a delete-one jackknife. All steps start from the same checkpoint state.\nActor loss uses normalized advantages and entropy weight 0.02. Critic loss is half the squared error.\nTargets, advantages and entropy noise stay fixed for finite differences. Global gradient norm cap is 0.5.',8.8)
    close()
    pdf.close()


if __name__=='__main__':
    report()
