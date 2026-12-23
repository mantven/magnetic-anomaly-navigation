"""Archive only saved Docker outputs. No training or inference."""
from pathlib import Path
import csv, shutil
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output'
REF = ROOT / 'reference/docker'
SEEDS = (17, 42, 71)
RUNS = ('F9','FN','RN','C10','CN','RX','L3')
MAP = ('NCC','STGRL','NCC_PF','STGRL_PF')
BANK = ('warm','cold','warm_exclusive','cold_exclusive')
SINGLE = ('single_warm','single_cold')
FIELDS = ('mean_abs_m','median_m','p95_m','within10_pct','ape_rmse_m','rpe1_rmse_m','rpe10_rmse_m')

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(name,rows):
    with (REF/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def tum(path,t):
    a=np.loadtxt(path)
    np.testing.assert_allclose(a[:,0],t,atol=1e-5,rtol=0)
    return a[:,1]+1j*a[:,2], (a[:,7]-1j*a[:,6])**2

def check(actual,expected):
    np.testing.assert_allclose(actual,expected,rtol=1e-7,atol=1e-6)

def main():
    REF.mkdir(parents=True,exist_ok=True)
    results=OUT/'results'
    nav=OUT/'navigation'
    for f in ('split','summary','versions','by_run','per_seed','coverage','route_summary','timing'):
        shutil.copyfile(results/(f+'.csv'),REF/('study_'+f+'.csv'))
    shutil.copyfile(nav/'aggregate.csv',REF/'aggregate.csv')
    names=[r['run'] for r in read(results/'split.csv') if r['split']=='test']
    per_seed=[]
    tracks={}
    for seed in SEEDS:
        folder=nav/str(seed)
        for f in ('bank_evo.csv','bank/summary.csv','bank/runs.csv'):
            shutil.copyfile(folder/f,REF/(str(seed)+'_'+Path(f).name))
        modes=read(folder/'bank_evo.csv')
        singles=read(folder/'bank/summary.csv')
        for method in MAP+BANK+SINGLE:
            errors=[]
            rel={1:[],10:[]}
            for run,name in zip(RUNS,names,strict=True):
                stem=folder/'tum'/('bank_'+run+'_')
                t=np.loadtxt(str(stem)+'ref.tum',usecols=0)
                gt,rot=tum(str(stem)+'ref.tum',t)
                if method in SINGLE:
                    tag='track30' if method=='single_warm' else 'cold30'
                    a=np.loadtxt(folder/'single'/f'{run}_{tag}.csv',skiprows=1,delimiter=',',usecols=(0,1,2))
                    np.testing.assert_allclose(a[:,0],t,rtol=0,atol=1e-5)
                    xy=a[:,1]+1j*a[:,2]
                else:
                    path=results/'tum'/f'{name}_{method}_{seed}.tum' if method in MAP else str(stem)+method+'.tum'
                    xy,ori=tum(path,t)
                    for d in rel:
                        rel[d].append(abs((gt[d:]-gt[:-d])*rot[:-d]-(xy[d:]-xy[:-d])*ori[:-d]))
                errors.append(abs(xy-gt))
                if seed==71 and method in BANK:
                    tracks[run+'_ref']=gt-gt[0]
                    tracks[run+'_time']=t-t[0]
                    tracks[run+'_'+method]=xy-gt[0]
            e=np.concatenate(errors)
            if len(e)!=6718: raise ValueError('Incomplete test')
            stats=[e.mean(),np.median(e),np.percentile(e,95),100*np.mean(e<=10),np.sqrt(np.mean(e**2))]
            if method in MAP:
                row=next(r for r in read(results/'per_seed.csv') if r['method']==method and int(r['seed'])==seed)
            elif method in BANK:
                row=next(r for r in modes if r['mode']==method and r['run']=='all')
            else:
                row=next(r for r in singles if r['method']=='single' and r['mode']==method[7:])
                check(stats[:4],[float(row[k]) for k in ('mae','median','p95','hit10')])
            if method not in SINGLE:
                stats.extend(np.sqrt(np.mean(np.concatenate(a)**2)) for a in rel.values())
                check(stats,[float(row[k]) for k in FIELDS])
                stats=[float(row[k]) for k in FIELDS]
            tracks[f'{method}_{seed}']=np.sort(e)
            per_seed.append(dict(method=method,seed=seed,n=len(e),**dict(zip(FIELDS,stats))))
    summary=[]
    for method in MAP+BANK+SINGLE:
        row=dict(method=method,n=6718,seeds=3)
        for field in FIELDS:
            a=[r[field] for r in per_seed if r['method']==method and field in r]
            row[field]=np.mean(a) if a else ''
            row[field+'_sd']=np.std(a,ddof=1) if a else ''
        summary.append(row)
    write('per_seed.csv',per_seed)
    write('summary.csv',summary)
    np.savez_compressed(REF/'plot_data.npz',**tracks)
    print('Verified 30 method/seed combinations, including 24 with evo.')

if __name__=='__main__':
    main()
