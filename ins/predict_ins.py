"""Input query requires no poses. Coordinates are provided only by reference maps."""
from rank import *
import argparse

def predict(v,t,imu,encoder='new'):
    nav=run(t,imu)
    a=estimate(Graph(Map(TRAIN,encoder=='new')),v,t,imu,nav)
    net=restore(D/f'{encoder}_full.pt')
    prob,risk=score(net,a)
    margin=float(np.load(D/f'{encoder}_margin.npy'))
    return nav,a,prob,risk,gate(prob,margin)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mag',type=Path)
    parser.add_argument('imu',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--encoder',choices=['old','new'],default='new')
    parser.add_argument('--choice',choices=['graph','hit','risk','gate'],default='graph')
    args=parser.parse_args()
    with args.mag.open(encoding='utf-8-sig') as file:headers=next(csv.reader(file))
    a=np.loadtxt(args.mag,delimiter=',',quotechar='"',skiprows=1,usecols=[headers.index(n) for n in ('timestamp','Mx','My','Mz')],ndmin=2)
    imu=np.load(args.imu)
    if len(a)<200 or not np.isfinite(a).all() or np.max(abs(np.diff(a[:,0])-.1))>.01:raise ValueError('Expected >=20 seconds at 10 Hz')
    if imu.ndim!=2 or imu.shape[1]!=7 or not np.isfinite(imu).all() or np.any(np.diff(imu[:,0])<0):raise ValueError('Check IMU format')
    nav,d,p,r,j=predict(a[:,1:],a[:,0],imu,args.encoder)
    idx=dict(graph=np.zeros_like(j),hit=p.argmax(1),risk=r.argmin(1),gate=j)[args.choice]
    rows=[]
    for i,stamp in enumerate(a[199::10,0]):
        x,y=d['pos'][i,idx[i]]
        row=dict(timestamp=stamp,selected=idx[i]+1,x=x,y=y)
        for h in range(3):
            for name,val in zip(['x','y','support','p10_','log_error_'],[*d['pos'][i,h],d['mass'][i,h],p[i,h],r[i,h]]):
                row[name+str(h+1)]=val
        rows.append(row)
    with args.output.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(1,user_api='blas'):main()
