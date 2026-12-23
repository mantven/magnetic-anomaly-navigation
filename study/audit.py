from predict import *
from scipy.spatial import cKDTree
import csv
def main():
    checks=[]
    for seed in SEEDS:
        path=D/'models'/str(seed)/'robust'
        m=dict(np.load(path/'map.npz'))
        forest=joblib.load(path/'forest.joblib')
        groups=[np.flatnonzero(m['cells']==i) for i in forest.classes_]
        for k in TEST:
            gt=load(k,False).xy
            t,raw=query(k)
            x=normalize(robust_raw(raw),m['mean'],m['scale'])
            top=np.argsort(-forest.predict_proba(features(x)),axis=1,kind='stable')[:,:3]
            best=cKDTree(m['xy']).query(gt)[0]
            limited=np.array([np.linalg.norm(m['xy'][np.concatenate([groups[j] for j in c])]-p,axis=1).min() for p,c in zip(gt,top)])
            z=np.load(RESULT/f'{seed}_{k}.npz')
            assert np.all(limited>=best-1.e-6)
            for name in ['NCC','STGRL']:
                e=np.linalg.norm(z[name][:,:2]-gt,axis=1)
                assert np.all(e>=limited-1.e-6)
            checks.append(dict(seed=seed,run=k,n=len(t),map10=int(sum(best<=10)),rf10=int(sum(limited<=10)),rf_floor_m=limited.mean()))
    write(RESULT/'coverage.csv',checks)
    with (RESULT/'timing.csv').open() as f:timing=list(csv.DictReader(f))
    for seed in SEEDS:
        subset=[r for r in checks if r['seed']==seed]
        print(seed,sum(r['map10'] for r in subset),sum(r['rf10'] for r in subset),sum(r['n']*r['rf_floor_m'] for r in subset)/6718)
        for method in ('NCC','STGRL'):
            print(method,sum(float(r['ms_per_fix'])*int(r['n']) for r in timing if r['method']==method and int(r['seed'])==seed)/6718)
if __name__=='__main__':main()
