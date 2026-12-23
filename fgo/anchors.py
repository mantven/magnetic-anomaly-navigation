"""K1-K7. Warm initialization, calibration and model selection on F8 only."""
import argparse
import csv
from dataclasses import dataclass
import json
import numpy as np
from repeatability.common import DATA, TEST, names
from .run import OUTPUT, CANDIDATE_FIELDS, read_columns, score
from .engine import solve
from .field import FieldMap

THRESHOLDS = dict(zip(('K1','K2','K3','K4','K5'),(.3,.5,.7,.8,.9)))


@dataclass(frozen=True)
class Policy:
    threshold: float
    interval: int
    sigma: float
    multi: bool = False


def write(path,rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def gaps(mask):
    # Number of consecutive seconds without a fix, including both ends.
    return np.diff(np.r_[-1,np.flatnonzero(mask),len(mask)])-1


def calibrate(errors):
    if len(errors)<10:
        raise ValueError('Too few F8 fixes for covariance calibration')
    # Median radial error of isotropic Gaussian XY is sigma * sqrt(2 ln 2).
    return max(1.,float(np.median(errors)/np.sqrt(2*np.log(2))))


class Route:
    def __init__(self,seed,name):
        self.name = name
        file = names[name]+'.csv'
        m = np.loadtxt(DATA/'mag_datas'/file,delimiter=',',skiprows=1,usecols=(0,4,5,6))
        p = np.loadtxt(DATA/'poses'/file,delimiter=',',skiprows=1,usecols=(0,2,3,11))
        np.testing.assert_array_equal(m[:,0],p[:,0])
        a = read_columns(OUTPUT/'navigation'/str(seed)/'candidates'/f'{name}_new.csv',
                         CANDIDATE_FIELDS,None)
        self.times,self.mag = m[:,0],m[9::10,1:]
        self.t,self.gt = p[199::10,0],p[199::10,1:]
        np.testing.assert_allclose(self.t,a[:,0],rtol=0,atol=1e-5)
        self.start = (p[9,1:3],p[9,3])
        self.imu = np.load(OUTPUT/'imu'/f'{name}.npy',allow_pickle=False)
        self.xy = a[:,1:].reshape(-1,3,3)[:,:,:2]
        self.conf = a[:,3::3]
        self.errors = np.linalg.norm(self.xy[:,0]-self.gt[:,:2],axis=1)

    def evaluate(self,root,label,policy,lag,field=None):
        path = root/f'{label}_{self.name}_dt{policy.interval}_lag{lag}'
        path.mkdir(parents=True,exist_ok=True)
        cache = path/'result.json'
        if cache.exists():
            row = json.loads(cache.read_text())
            if row['threshold']!=policy.threshold or row['sigma']!=policy.sigma:
                raise ValueError(f'Incompatible cached policy in {path}')
            return row,path
        result = solve(self.times,self.imu,self.xy,self.conf,self.start,lag,
                       field_mode='off' if field is None else 'delta',field_map=field,
                       mag=self.mag,association='mixture' if policy.multi else 'fixed',policy=policy)
        eligible = self.conf[:,0]>=policy.threshold
        used = result['choice']>0
        row = dict(method=label,run=self.name,lag=lag,**vars(policy),
                   eligible=int(eligible.sum()),eligible_gap_max=int(gaps(eligible).max()),
                   fixes=int(used.sum()),gap_max=int(gaps(used).max()),
                   gap_p95=float(np.percentile(gaps(used),95)),
                   delta_used=int((result['field_status']=='used').sum()))
        row['first_fix_median_m'] = float(np.median(self.errors[eligible])) if eligible.any() else None
        cols = [self.t,eligible,result['choice'],result['delayed_choice'],self.conf[:,0],
                result['nis'],result['available']]
        header = 'timestamp,eligible_first,choice,delayed_choice,p10_1,nis,available'
        for key in ('live','delayed'):
            states = result[key]
            if not np.isfinite(states).all():
                raise ArithmeticError('Warm trajectory has missing states')
            metrics = score(key,self.t,self.gt,states,np.ones(len(states),bool))
            row.update({key+'_'+k:v for k,v in metrics.items() if k!='method'})
            cols.extend([*states.T,np.linalg.norm(states[:,:2]-self.gt[:,:2],axis=1)])
            header += f',{key}_x,{key}_y,{key}_yaw,{key}_error'
        cols.append(self.errors)
        header += ',first_error'
        np.savetxt(path/'trajectory.csv',np.column_stack(cols),delimiter=',',header=header,comments='',fmt='%.9f')
        tmp = path/'result.tmp'
        tmp.write_text(json.dumps(row,allow_nan=False,default=lambda v:v.item()))
        tmp.replace(cache)
        print(path.name,'live median',round(row['live_median_m'],3),'fixes',row['fixes'],flush=True)
        return row,path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=71)
    parser.add_argument('--lags',type=int,nargs='+',default=[20])
    parser.add_argument('--run',choices=['validation','all',*TEST],default='all')
    args = parser.parse_args()
    if min(args.lags)<1 or len(set(args.lags))!=len(args.lags):
        parser.error('Use unique positive lags')
    root = OUTPUT/'fgo'/('K_'+str(args.seed)+'_lags'+'-'.join(map(str,args.lags)))
    root.mkdir(exist_ok=True,parents=True)
    val = Route(args.seed,'F8')
    grid = []
    scales = {}
    for label,tau in THRESHOLDS.items():
        scales[label] = calibrate(val.errors[val.conf[:,0]>=tau])
        for lag in args.lags:
            for dt in (1,2,4):
                policy = Policy(tau,dt,scales[label])
                grid.append(val.evaluate(root,label,policy,lag)[0])
    write(root/'validation.csv',grid)
    best = min(grid,key=lambda r:(r['live_median_m'],r['live_ape_rmse_m']))
    print('F8 selection',best,flush=True)
    (root/'selection.json').write_text(json.dumps(best,indent=2))
    if args.run=='validation':
        return
    field = FieldMap.from_train()
    rows,summary = [],[]
    tracks = {}
    for run in TEST if args.run=='all' else [args.run]:
        route = Route(args.seed,run)
        for label in [*THRESHOLDS,'K6','K7']:
            base = label if label in THRESHOLDS else best['method']
            pol = Policy(THRESHOLDS[base],best['interval'],scales[base],label=='K7')
            row,path = route.evaluate(root,label,pol,best['lag'],field if label in ('K6','K7') else None)
            rows.append(row)
            tracks.setdefault(label,[]).append(np.loadtxt(path/'trajectory.csv',delimiter=',',
                                                         skiprows=1,usecols=(10,14,1,15),ndmin=2))
    write(root/f'routes_{args.run}.csv',rows)
    for label,parts in tracks.items():
        group = [r for r in rows if r['method']==label]
        data = np.vstack(parts)
        first = data[data[:,2]>0,3]
        for j,key in enumerate(('live','delayed')):
            e = data[:,j]
            summary.append(dict(method=label,track=key,n=len(e),median_m=np.median(e),
                                mae_m=e.mean(),ape_rmse_m=np.sqrt(np.mean(e**2)),
                                p95_m=np.percentile(e,95),within10_pct=100*np.mean(e<=10),
                                first_coverage_pct=100*len(first)/len(e),
                                first_median_m=np.median(first) if len(first) else None,
                                fixes=sum(r['fixes'] for r in group),
                                max_gap_s=max(r['gap_max'] for r in group)))
    write(root/f'summary_{args.run}.csv',summary)
    print(root)


if __name__=='__main__':
    main()
