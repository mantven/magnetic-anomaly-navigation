from pathlib import Path
import sys,time
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'graph'))
from model import Graph,configure,refine,load,TRAIN,TEST,HERE,wrap,threadpool_limits,OUT,inertial,cKDTree
from core import Bank,difference,signal,Encoder
from strapdown import run,Rotation
import torch,numpy as np
RES=D/'results'
RES.mkdir(exist_ok=True)
class Map(Bank):
    skip_export=True
    def __init__(self,keys,new):
        self.keys=keys
        path=D if new else D.parent/'STGRL'/'results'/'robust'
        with np.load(path/('scale.npz' if new else 'map.npz')) as d:
            self.mean,self.scale=d['mean'],d['scale']
        self.net=Encoder(8)
        self.net.load_state_dict(torch.load(path/('mag.pt' if new else 'encoder.pt'),map_location='cpu',weights_only=True))
        self.net.eval()
        refs=[load(k) for k in keys]
        self.xy=np.vstack([q.xy[9::10] for q in refs])
        self.lens=[len(q.v)//10 for q in refs]
        self.m=np.vstack([signal(q.v,1) for q in refs])
        self.dyaw=np.concatenate([difference(np.unwrap(q.yaw[9::10])) for q in refs])
        self.z=np.vstack([self.encode(q.v) for q in refs])
        self.tree=cKDTree(self.xy)
        self.reliability(refs,np.linalg.norm(self.z,axis=1)>.9)

def estimate(g,v,t,imu,nav,lag=0):
    b=g.b
    if nav is None:g.inputs(v,t,imu)
    else:
        b.inputs(v,t)
        g.y=np.unwrap(Rotation.from_quat(nav[:,6:10]).as_euler('xyz')[:,2])
        g.p=nav[:,31]+1j*nav[:,32]
        g.nt=len(g.y)
        g.dtheta=difference(g.y,1)
        g.ds=abs(difference(g.p,1))
        b.imu=np.log1p(((difference(g.y)[:,None]-b.dyaw)/.22)**2).astype('f')
    configure(g)
    f=g.solve(lag)
    ids,mass=g.modes(f[19:])
    residual=[]
    p=refine(g,f,ids,diagnostics=residual)
    t0=np.arange(19,g.nt)[:,None]
    start=g.starts[g.track[ids]]
    # Each history follows the present reference branch, not past rank numbers.
    base=[np.log(mass+1.e-9),np.log(f[t0,ids]+1.e-12),np.broadcast_to([0,1,2],ids.shape)]
    motion=[];mag=[]
    for h in (1,4,12,35):
        j=np.maximum(ids-h,start)
        t1=np.maximum(0,t0-h)
        rot=wrap((g.y[t0]-g.y[t1])-(g.rot[ids]-g.rot[j]))
        step=(g.p[t0]-g.p[t1])*np.exp(1j*(g.rot[j]-g.y[t1]))
        pred=g.xy[ids]-g.xy[j]
        motion.extend([abs(rot),abs(step-pred[:,:,0]-1j*pred[:,:,1])/np.sqrt(h)])
        base.append(np.log(f[t1,j]+1.e-12))
        for a in (b.h,b.dz,1-b.sim):
            mag.append(np.mean([a[np.maximum(0,t0-i),np.maximum(ids-i,start)] for i in range(0,h,max(1,h//6))],axis=0))
    mag.extend([b.rel[ids,0],b.rel[ids,1]])
    x=np.stack(base+motion+mag+residual,axis=-1).astype('f')
    assert x.shape[-1]==33 and np.isfinite(x).all()
    return dict(pos=p,features=x,mass=mass,ids=ids)

def cache(k,graphs):
    print('start',k,flush=True)
    q=load(k)
    a=np.load(HERE/'imu'/(k+'.npy'))
    nav=run(q.t,a)
    assert len(nav)==len(q.t)//10
    np.save(RES/(k+'_nav.npy'),nav)
    if k not in TRAIN:
        free=run(q.t[:610],a,False)
        np.save(RES/(k+'_free.npy'),free)
    for name,g in graphs.items():
        modes=['ins'] if k in TRAIN else ['ins','planar']
        for mode in modes:
            result=estimate(g,q.v,q.t,a,nav if mode=='ins' else None)
            e=np.linalg.norm(result['pos']-q.xy[199::10,None],axis=-1)
            print(k,name,mode,e[:,0].mean(),flush=True)
            np.savez(RES/f'{k}_{name}_{mode}.npz',**result,error=e)
def maps(keys):
    return {'new': Graph(Map(keys,True))}
def main():
    torch.set_num_threads(3)
    with threadpool_limits(1,user_api='blas'):
        if 'train' not in sys.argv:
            graphs=maps(TRAIN)
            for k in ['F8']+TEST:cache(k,graphs)
            del graphs
        if 'test' not in sys.argv:
            for k in TRAIN:
                if not (HERE/'imu'/(k+'.npy')).exists():raise FileNotFoundError(k)
                cache(k,maps([j for j in TRAIN if j!=k]))
if __name__=='__main__':main()
