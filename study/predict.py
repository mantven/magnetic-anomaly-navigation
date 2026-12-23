from fit import *
import numpy as np, joblib, torch
from data import TRAIN,VALID,TEST,DATA,windows,normalize,robust_raw,features,load
from network import Encoder,embed
from train import search,write
from baselines import standard,particles
from threadpoolctl import threadpool_limits
from time import perf_counter as clock
RESULT=D/'results'
RESULT.mkdir(exist_ok=True)
def ncc(x):
    return standard(x).reshape(len(x),-1)/np.sqrt(np.float32(x.shape[1]*x.shape[2]))
def query(k):
    # Timestamps and four magnetic channels only.
    v=np.loadtxt(DATA/'mag_datas'/(k+'.csv'),skiprows=1,usecols=(0,4,5,6,7),delimiter=',')
    raw,end=windows(v[:,1:])
    return v[end,0],raw
def main():
    write(RESULT/'split.csv',[dict(split=label,run=k) for label,keys in [('train',TRAIN),('validation',VALID),('test',TEST)] for k in keys])
    assert len(set(TRAIN+VALID+TEST))==14
    xy=np.vstack([load(k,False).xy for k in TRAIN])
    yaw=np.concatenate([np.loadtxt(DATA/'poses'/(k+'.csv'),delimiter=',',skiprows=1,usecols=-1)[199::10] for k in TRAIN])
    timing=[]
    for seed in SEEDS:
        path=D/'models'/str(seed)/'robust'
        m=dict(np.load(path/'map.npz'))
        np.testing.assert_array_equal(xy,m['xy'])
        rf=joblib.load(path/'forest.joblib')
        rf.n_jobs=1
        assert rf.random_state==seed
        net=Encoder(8)
        net.load_state_dict(torch.load(path/'encoder.pt',weights_only=True,map_location='cpu'))
        banks={'NCC':ncc(m['raw']),'STGRL':m['bank']}
        for k in TEST:
            t,raw=query(k)
            outputs={'timestamp':t}
            start=clock()
            mag=robust_raw(raw)
            x=normalize(mag,m['mean'],m['scale'])
            prob=rf.predict_proba(features(x))
            top=np.argsort(-prob,axis=1,kind='stable')[:,:3]
            common=clock()-start
            for meth,bank in banks.items():
                start=clock()
                z=embed(net,x) if meth=='STGRL' else ncc(mag)
                idx,count=search(z,bank,m['cells'],top)
                cost=clock()-start
                # Additional comparison with the same bootstrap PF and full soft cell prior.
                sim=z@bank.T
                scores=sim*3+.25*np.log(.01+prob[:,m['cells']])
                pf=particles(scores,m['lengths'],seed=seed)
                for name,ids in [(meth,idx),(meth+'_PF',pf)]:
                    outputs[name]=np.c_[xy[ids],yaw[ids]]
                timing.append(dict(seed=seed,run=k,method=meth,n=len(t),epoch=int(m['epoch']),common_s=common,fine_s=cost,ms_per_fix=1000*(common+cost)/len(t)))
            np.savez(RESULT/f'{seed}_{k}.npz',**outputs)
            print(seed,k,len(t),flush=True)
    write(RESULT/'timing.csv',timing)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(1,user_api='blas'):main()
