"""Short disposable CUDA check. No production weights or logs."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from highway_rl.rl.checkpoint import restore, save
from .train import build, step
from .config import MODELS, N, OBSERVATIONS
from highway_rl.rl.a2c.end_to_end import DISCOUNT


def verify():
    assert DISCOUNT == .99**(1/5)
    with TemporaryDirectory() as tmp:
        for kind in MODELS:
            c=build(kind,0)
            assert c.e.observe().shape==(N, OBSERVATIONS)
            # Force timeout on the first physical tick, away from vehicles.
            c.e.tick.fill_(199)
            c.e.count.zero_()
            from highway_rl.simulation.dynamics import integrate
            state=c.e.ego.clone()
            entry=c.e.entry.clone()
            c.graph.replay()
            x=c.batch[0]
            if kind=='direct':
                assert (x[:,-5]==5).all()
                a,rate=x[:,-3].double(),x[:,-2].double()
                c.e.ego.copy_(torch.stack(integrate(state,a,rate)))
                c.e.entry.copy_(entry)
                c.e.count.zero_()
                terminal=c.model.predict_values(c.e.observe()).flatten()
                expected=-5.01+.005*c.e.ego[0]-.002*a.square()+DISCOUNT*terminal
                torch.testing.assert_close(x[:,-6],expected.float())
            if kind!='direct':
                assert (x[:,-6]==5).all()
                v=x[:,0]*15
                if kind=='slot':
                    a=(.8*(10-v)).clamp(-8,5)
                else:
                    from highway_rl.rl.a2c.actions import acceleration
                    a=acceleration(x[:,-3])
                expected=-5.01+.005*(.1*v+.005*a)-.002*a.square()+.99*x[:,-1]
                torch.testing.assert_close(x[:,-7],expected,atol=2e-6,rtol=1e-6)
            c=build(kind,1)
            initial=[v.clone() for v in c.model.parameters()]
            step(c)
            assert any(not torch.equal(a,b) for a,b in zip(initial,c.model.parameters()))
            total=N*c.steps
            save(c,total,0,Path(tmp))
            stats=step(c)
            d=build(kind,1)
            assert restore(d,Path(tmp)/f'state_{total}.pt')==(total,0)
            again=step(d)
            assert stats==again,(stats,again)
            for a,b in zip(c.model.parameters(),d.model.parameters()):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
            print(kind,'verified',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        verify()
