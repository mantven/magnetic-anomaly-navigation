from pathlib import Path
import sys, os
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'STGRL'))
import data as d
from network import Encoder,embed,pairs,loss_fn
import torch,numpy as np
from threadpoolctl import threadpool_limits

def train():
    seed=int(os.environ.get("NAV_SEED","71"))
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    rng=np.random.default_rng(seed)
    runs=[d.load(k,False) for k in d.TRAIN]
    v=d.load(d.VALID[0],False)
    raw=np.vstack([q.x for q in runs])
    xy=np.vstack([q.xy for q in runs])
    m=d.robust_raw(raw)
    mu,sd=m.mean((0,1)),m.std((0,1)).clip(.001)
    x=d.normalize(m,mu,sd)
    vx=d.normalize(d.robust_raw(v.x),mu,sd)
    net=Encoder(8)
    opt=torch.optim.AdamW(net.parameters(),lr=.0008)
    pp=pairs(runs)
    y=torch.tensor(xy-xy.min(0),dtype=torch.float32)
    best=-1
    for epoch in range(1,17):
        aug=d.robust_raw(raw,rng)
        aug[:,:,:3]+=rng.normal(0,.15,aug[:,:,:3].shape)
        aug[:,:,3]=np.linalg.norm(aug[:,:,:3],axis=2)
        tx=torch.from_numpy(d.normalize(aug,mu,sd))
        net.train()
        losses=[]
        for batch in np.array_split(rng.permutation(pp),int(np.ceil(len(pp)/128))):
            opt.zero_grad()
            loss=loss_fn(net,tx,y,torch.tensor(batch,dtype=torch.long))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.item())
        idx=(embed(net,vx)@embed(net,x).T).argmax(1)
        err=np.linalg.norm(xy[idx]-v.xy,axis=1)
        score=np.mean(err<=10)
        print(epoch,np.mean(losses),score,err.mean(),flush=True)
        if score>best:
            best=score
            torch.save(net.state_dict(),D/'mag.pt')
            np.savez(D/'scale.npz',mean=mu,scale=sd,epoch=epoch)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):train()
