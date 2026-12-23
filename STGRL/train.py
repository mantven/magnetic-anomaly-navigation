"""Run from any directory with the project's Python interpreter."""
import csv, argparse
import numpy as np
import torch, joblib
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
from data import robust_raw, HERE, TRAIN, VALID, TEST, load, features, normalize
from network import Encoder, pairs, loss_fn, embed

OUT=HERE/'results'
SEED=42

def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def coarse(forest,x):
    return np.argsort(-forest.predict_proba(features(x)),axis=1,kind='stable')[:,:3]

def search(query,bank,cells,top):
    # Score only references in shortlisted cells. Input query has no pose labels.
    groups=[np.flatnonzero(cells==i) for i in range(cells.max()+1)]
    idx=np.empty(len(query),int)
    counts=np.empty(len(query),int)
    for i,labels in enumerate(top):
        candidates=np.concatenate([groups[k] for k in labels])
        idx[i]=candidates[np.argmax(bank[candidates]@query[i])]
        counts[i]=len(candidates)
    return idx,counts

def fit(mode,epochs):
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    path=OUT/mode
    path.mkdir(exist_ok=True,parents=True)
    runs=[load(k,mode=='attitude') for k in TRAIN]
    val=load(VALID[0],mode=='attitude')
    raw=np.vstack([r.x for r in runs])
    xy=np.vstack([r.xy for r in runs])
    original=raw
    if mode=='robust':
        raw=robust_raw(original)
        val.x=robust_raw(val.x)
    mean,scale=raw.mean((0,1)),raw.std((0,1)).clip(.001)
    x=normalize(raw,mean,scale)
    vx=normalize(val.x,mean,scale)
    _,cells=np.unique(np.floor((xy-xy.min(0))/80).astype(int),axis=0,return_inverse=True)
    cells=cells.ravel()
    forest=RandomForestClassifier(n_estimators=160,min_samples_leaf=2,random_state=SEED,n_jobs=2)
    if mode=='robust':
        aug=[features(normalize(robust_raw(original,rng),mean,scale)) for _ in range(3)]
        forest.fit(np.vstack([features(x)]+aug),np.tile(cells,4))
    else:
        forest.fit(features(x),cells)
    joblib.dump(forest,path/'forest.joblib',compress=3)
    top=coarse(forest,vx)
    net=Encoder(x.shape[-1])
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    pos=pairs(runs)
    print(mode,'map',len(x),'zones',cells.max()+1,'pairs',len(pos),flush=True)
    history=[]
    best=float('inf')
    tx=torch.from_numpy(x)
    ty=torch.tensor(xy-xy.min(0),dtype=torch.float32)
    for epoch in range(1,epochs+1):
        if mode=='robust':
            tx=torch.from_numpy(normalize(robust_raw(original,rng),mean,scale))
        net.train()
        losses=[]
        for batch in np.array_split(rng.permutation(pos),int(np.ceil(len(pos)/128))):
            opt.zero_grad()
            loss=loss_fn(net,tx,ty,torch.from_numpy(batch).long())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.item())
        bank=embed(net,x)
        idx,_=search(embed(net,vx),bank,cells,top)
        err=np.linalg.norm(xy[idx]-val.xy,axis=1)
        history.append(dict(epoch=epoch,loss=np.mean(losses),val_mae=err.mean(),val_median=np.median(err)))
        print(mode,epoch,round(np.mean(losses),3),round(err.mean(),2),flush=True)
        if err.mean()<best:
            best=err.mean()
            torch.save(net.state_dict(),path/'encoder.pt')
            np.savez_compressed(path/'map.npz',mean=mean,scale=scale,xy=xy,cells=cells,bank=bank,
                                epoch=epoch,lengths=[len(r.x) for r in runs],raw=raw)
        write(path/'training.csv',history)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=16)
    parser.add_argument('--mode',choices=['mag','attitude','robust','all'],default='all')
    args=parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=1,user_api='blas'):
        for mode in (['mag','attitude','robust'] if args.mode=='all' else [args.mode]):
            fit(mode,args.epochs)
