"""Shared candidate scorer. No query coordinates, route IDs or time as network inputs."""
import os
from experiment import *
from model import stats
from torch import nn
import csv
groups={'prior':slice(0,7),'motion':slice(7,15),'mag':slice(15,29),'residual':slice(29,33)}
def save(name,rows):
    with (RES/name).open('w',newline='',encoding='utf-8-sig') as file:
        w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def fetch(keys,encoder,mode='ins'):
    items=[]
    for k in keys:
        with np.load(RES/f'{k}_{encoder}_{mode}.npz') as data:items.append(dict(data))
    return {k:np.concatenate([d[k] for d in items]) for k in items[0]}

class Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(33))
        self.register_buffer('scale',torch.ones(33))
        self.register_buffer('mask',torch.ones(33))
        self.net=nn.Sequential(nn.Linear(66,48),nn.SiLU(),nn.Dropout(.15),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,2))
    def forward(self,x):
        z=((x-self.mean)/self.scale).clamp(-5,5)*self.mask
        return self.net(torch.cat([z,z-z.mean(1,keepdim=True)],-1))
def loss(y,e):
    return nn.functional.binary_cross_entropy_with_logits(y[:,:,0],(e<=10).float())+.25*nn.functional.smooth_l1_loss(y[:,:,1],torch.log1p(e))

def fit(tr,va,path,omit):
    torch.manual_seed(int(os.environ.get("NAV_SEED","71")))
    net=Scorer()
    x=torch.tensor(tr['features'])
    e=torch.Tensor(tr['error'])
    vx=torch.tensor(va['features'])
    ve=torch.Tensor(va['error'])
    net.mean.copy_(x.mean((0,1)))
    net.scale.copy_(x.std((0,1)).clamp_min(.0001))
    if omit:net.mask[groups[omit]]=0
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    best=np.inf
    for epoch in range(25):
        net.train()
        for ids in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            l=loss(net(x[ids]),e[ids])
            l.backward()
            opt.step()
        net.eval()
        with torch.no_grad():score=loss(net(vx),ve).item()
        if score<best:
            best=score
            torch.save(net.state_dict(),path)
    return restore(path)
def restore(path):
    net=Scorer()
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return net.eval()
@torch.no_grad()
def score(net,a):
    y=net(torch.tensor(a['features']))
    return y[:,:,0].sigmoid().numpy(),y[:,:,1].numpy()

def gate(prob,margin):
    pick=prob.argmax(1)
    return np.where(prob.max(1)-prob[:,0]>margin,pick,0)
def select(a,j):
    return a[np.arange(len(j)),j]

def metrics(err,idx):
    first=err[:,0]
    chosen=select(err,idx)
    return dict(**stats(chosen),switches=int((idx!=0).sum()),rescued=int(((first>10)&(chosen<=10)).sum()),lost=int(((first<=10)&(chosen>10)).sum()))

def main():
    torch.set_num_threads(2)
    rows=[];runs=[];cal=[];val=[];coverage=[]
    for enc in ['new']:
        tr=fetch(TRAIN,enc);va=fetch(['F8'],enc)
        te=fetch(TEST,enc)
        err=te['error']
        counts=[len(fetch([k],enc)['error']) for k in TEST]
        def record(name,e,idx):
            rows.append(dict(method=enc+'_'+name,**metrics(e,idx)))
            start=0
            for k,n in zip(TEST,counts):
                s=slice(start,start+n)
                runs.append(dict(method=enc+'_'+name,run=k,**metrics(e[s],idx[s])))
                start+=n
        zeros=np.zeros(len(err),int)
        record('planar',fetch(TEST,enc,'planar')['error'],zeros)
        record('ins',err,zeros)
        record('oracle',err,err.argmin(1))
        def evaluate(name,prob):
            y=(err<=10).astype(float)
            cal.append(dict(encoder=enc,model=name,brier=((prob-y)**2).mean(),brier1=((prob[:,0]-y[:,0])**2).mean(),mean_prob=prob.mean(),hit=y.mean()))
        evaluate('rank_frequency',np.broadcast_to((tr['error']<=10).mean(0),err.shape))
        for omit in ['motion','mag','residual','prior',None]:
            name='without_'+omit if omit else 'full'
            net=fit(tr,va,D/f'{enc}_{name}.pt',omit)
            p,risk=score(net,te)
            evaluate(name,p)
            record(name,err,gate(p,0))
            if omit:continue
            record('risk',err,risk.argmin(1))
            for policy,idx in [('graph',zeros),('hit',gate(p,0))]:
                chosen=select(err,idx)
                for threshold in [0,.3,.5,.7,.8,.9]:
                    mask=select(p,idx)>=threshold
                    if mask.any():
                        coverage.append(dict(encoder=enc,policy=policy,threshold=threshold,
                            coverage=mask.mean()*100,**stats(chosen[mask])))
            pv,_=score(net,va)
            options=[]
            for margin in [0,.05,.1,.2,.3,.5,1.]:
                result=metrics(va['error'],gate(pv,margin))
                val.append(dict(encoder=enc,margin=margin,**result))
                options.append((result['mae'],margin))
            margin=min(options)[1]
            record('gate',err,gate(p,margin))
            np.save(D/f'{enc}_margin.npy',margin)
            for k in TEST:
                d=fetch([k],enc)
                prob,r=score(net,d)
                q=load(k)
                fields=['timestamp','best_hit','gated','min_log_error']
                values=[q.t[199::10],gate(prob,0)+1,gate(prob,margin)+1,r.argmin(1)+1]
                for h in range(3):
                    fields.extend([c+str(h+1) for c in ('x','y','p10_','error_')])
                    values.extend([*d['pos'][:,h].T,prob[:,h],d['error'][:,h]])
                np.savetxt(RES/f'{k}_{enc}.csv',np.column_stack(values),delimiter=',',header=','.join(fields),comments='',fmt='%.9f')
    for file,data in [('metrics',rows),('runs',runs),('confidence',cal),('validation',val),('coverage',coverage)]:save(file+'.csv',data)
    for r in rows:print(r['method'],round(r['mae'],2),round(r['hit10'],2),r['switches'])
if __name__=='__main__':main()
