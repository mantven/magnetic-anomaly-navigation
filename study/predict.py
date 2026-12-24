from fit import *
import numpy as np, joblib, torch
from data import TRAIN,VALID,TEST,DATA,windows,normalize,robust_raw,features,load
from particles import particles
from network import Encoder,embed
from train import search,write
from threadpoolctl import threadpool_limits
from time import perf_counter as clock
RESULT=D/'results'
RESULT.mkdir(exist_ok=True)
def ncc(x):
    standardized = (x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1e-6)
    return standardized.reshape(len(x),-1)/np.sqrt(np.float32(x.shape[1]*x.shape[2]))
def query(k):
    # Timestamps and four magnetic channels only.
    v=np.loadtxt(DATA/'mag_datas'/(k+'.csv'),skiprows=1,usecols=(0,4,5,6,7),delimiter=',')
    raw,end=windows(v[:,1:])
    return v[end,0],raw
def main(vector=False):
    if vector:
        folder = RESULT/'vector'
        folder.mkdir(exist_ok=True)
        measured = ncc(np.vstack([query(k)[1] for k in TRAIN]))
    else:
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
        if vector:
            banks = {'NCC_VECTOR':measured, 'STGRL':m['bank']}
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
                z=embed(net,x) if meth=='STGRL' else ncc(raw if vector else mag)
                if not vector:
                    idx,count=search(z,bank,m['cells'],top)
                    cost=clock()-start
                pf = particles(z, bank, prob, m['cells'], m['lengths'], seed)
                outputs[meth+'_PF'] = np.c_[xy[pf], yaw[pf]]
                if vector:
                    continue
                outputs[meth]=np.c_[xy[idx],yaw[idx]]
                timing.append(dict(seed=seed,run=k,method=meth,n=len(t),epoch=int(m['epoch']),common_s=common,fine_s=cost,ms_per_fix=1000*(common+cost)/len(t)))
            if vector:
                src = RESULT/'ablation'/f'{seed}_{k}.npz'
                if not src.exists():
                    raise SystemExit(f'Missing {src}. Run study/ablation.py first.')
                with np.load(src) as saved:
                    np.testing.assert_array_equal(saved['timestamp'], t)
                    np.testing.assert_array_equal(saved['cells'], top)
                    for key in (*banks, 'NIM_VECTOR'):
                        anchors = saved[key]
                        if anchors.shape != (len(t),3) or not np.isfinite(anchors).all():
                            raise ValueError(f'Invalid {key} anchors in {src}')
                        outputs[key] = anchors
                tmp = folder/f'{seed}_{k}.tmp.npz'
                np.savez(tmp, **outputs)
                tmp.replace(folder/f'{seed}_{k}.npz')
                print(seed,k,len(t),flush=True)
                continue
            np.savez(RESULT/f'{seed}_{k}.npz',**outputs)
            print(seed,k,len(t),flush=True)
    if not vector:
        write(RESULT/'timing.csv',timing)
if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--vector", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(1,user_api='blas'):main(args.vector)
