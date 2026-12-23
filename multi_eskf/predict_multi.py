from run_bank import save
from bank import *
from predict_ins import predict,torch,threadpool_limits
import argparse,csv

def export(path,t,a):
    rows=[]
    a={k:a[k] for k in ('selected','state','event','association','score','age')}
    for i,b in enumerate(a['selected']):
        x,y=a['state'][i,b,:2]
        row=dict(timestamp=t[i],branch=int(b+1),x=x,y=y)
        for j in range(3):
            values=(*a['state'][i,j,:2],a['event'][i,j],a['association'][i,j],a['score'][i,j],a['age'][i,j])
            row.update({name+str(j+1):v for name,v in zip(['x','y','event','candidate','score','age'],values)})
        rows.append(row)
    save(path,rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mag',type=Path)
    parser.add_argument('imu',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--exclusive',action='store_true')
    parser.add_argument('--start',type=float,nargs=3,metavar=('X','Y','YAW_RAD'))
    args=parser.parse_args()
    side=args.out.with_suffix('.npz')
    if args.out.suffix.lower()!='.csv' or args.out.exists() or side.exists():raise ValueError('Specify unused .csv path and .npz stem')
    with args.mag.open(encoding='utf-8-sig') as file:headers=next(csv.reader(file))
    x=np.loadtxt(args.mag,delimiter=',',quotechar='"',skiprows=1,usecols=[headers.index(n) for n in ('timestamp','Mx','My','Mz')],ndmin=2)
    imu=np.load(args.imu)
    if len(x)<200 or not np.isfinite(x).all() or np.max(abs(np.diff(x[:,0])-.1))>.01:raise ValueError('Mag 10 Hz')
    if imu.ndim!=2 or imu.shape[1]!=7 or not np.isfinite(imu).all() or np.any(np.diff(imu[:,0])<0):raise ValueError('IMU format')
    start=None if args.start is None else (np.array(args.start[:2]),args.start[2])
    torch.set_num_threads(3)
    with threadpool_limits(1,user_api='blas'):
        _,a,prob,_,_=predict(x[:,1:],x[:,0],imu)
        out=infer(x[:,0],imu,a['pos'],prob,a['ids'],start,exclusive=args.exclusive)
        t=x[199::10,0]
        export(args.out,t,out)
        np.savez(side,timestamp=t,**out)
