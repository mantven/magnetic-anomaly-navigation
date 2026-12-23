from model import *
def long_factor(g,duration=25):
    # Compare net turn over a longer arc, with tolerance to moderate speed variations.
    t=np.arange(g.nt)
    j=np.arange(g.n)
    hist=np.maximum(t-duration,0)
    turn=g.y-g.y[hist]
    old=np.maximum(j-duration,g.starts[g.track])
    mapturn=g.rot-g.rot[old]
    diff=wrap(turn.astype('f')[:,None]-mapturn.astype('f'))
    cost=np.log1p((diff/.4)**2)
    cost[:duration]=0
    cost[:,j-old<duration]=0
    return cost
def run():
    g=Graph(setup())
    rows=[]
    for k in ['F8']+TEST:
        r=load(k)
        g.inputs(r.v,r.t,np.load(HERE/'imu'/(k+'.npy')))
        g.potentials(.15,.05,.4,.001)
        obs=g.obs
        for d in (15,35):
            cost=long_factor(g,d)
            for gain in (.08,.25):
                g.obs=obs*np.exp(-gain*cost)
                p=predict(g)[0][:,0]
                e=np.linalg.norm(p-r.xy[199::10],axis=1)
                rows.append(dict(run=k,duration=d,gain=gain,**stats(e)))
                print(k,d,gain,round(e.mean(),2),flush=True)
        write('long.csv',rows)
if __name__=='__main__':
    with threadpool_limits(1):run()
