from fit import *
import argparse
import hashlib
import numpy as np,csv
from scipy.spatial.transform import Rotation
from evo.core import metrics as em
from evo.core.trajectory import PoseTrajectory3D
from importlib.metadata import version
from data import TEST,DATA
RESULT=D/'results'
TRAJ=RESULT/'tum'
TRAJ.mkdir(exist_ok=True)
def write(name,rows):
    with (RESULT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as file:
        w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def pose(t,a,path):
    yaw=a[:,2]
    quat=np.c_[np.cos(yaw/2),np.zeros((len(a),2)),np.sin(yaw/2)]
    xyz=np.c_[a[:,:2],np.zeros(len(a))]
    np.savetxt(TRAJ/(path+'.tum'),np.c_[t,xyz,quat[:,[1,2,3,0]]],fmt='%.12f')
    return PoseTrajectory3D(xyz,quat,t)
def errors(t,gt,a,name,reference):
    est=pose(t,a,name)
    vals=[]
    for delta in [0,1,10]:
        m=em.RPE(em.PoseRelation.translation_part,delta=delta,delta_unit=em.Unit.frames,all_pairs=True) if delta else em.APE(em.PoseRelation.translation_part)
        m.process_data((reference,est))
        assert len(m.error)==len(t)-delta
        if not delta:check=np.linalg.norm(gt[:,:2]-a[:,:2],axis=1)
        else:
            def move(v):
                xy=v[:,0]+1j*v[:,1]
                return (xy[delta:]-xy[:-delta])*np.exp(-1j*v[:-delta,2])
            check=abs(move(gt)-move(a))
        np.testing.assert_allclose(m.error,check,rtol=0,atol=1.e-6)
        vals.append(m.error)
    return vals
def metrics(vals):
    e=vals[0]
    return dict(n=len(e),mean_abs_m=e.mean(),median_m=np.median(e),p95_m=np.percentile(e,95),within10_pct=100*np.mean(e<=10),
        ape_rmse_m=np.sqrt(np.mean(e**2)),rpe1_rmse_m=np.sqrt(np.mean(vals[1]**2)),rpe10_rmse_m=np.sqrt(np.mean(vals[2]**2)))
def main(with_graph, local=False, soft=False, implicit=False, maps=False, ablation=False, vector=False):
    global RESULT, TRAJ
    methods = ('NCC', 'STGRL')
    sources = ('NCC', 'STGRL', 'NCC_PF', 'STGRL_PF')
    if with_graph:
        methods += tuple(source + '_FGO' for source in sources)
    if vector:
        RESULT = RESULT/'vector'
        TRAJ = RESULT/'tum'
        TRAJ.mkdir(exist_ok=True, parents=True)
        sources = ('NCC_VECTOR','NIM_VECTOR','STGRL','NCC_VECTOR_PF','STGRL_PF')
        methods = tuple(m+'_FGO' for m in sources)
    if ablation:
        RESULT = RESULT/'ablation'
        TRAJ = RESULT/'tum'
        TRAJ.mkdir(exist_ok=True, parents=True)
        methods = ('NCC_VECTOR','NCC_SCALAR','NIM_SCALAR','NIM_VECTOR','STGRL')
    if maps:
        digests = {s:hashlib.sha256((RESULT/'implicit'/f'map_{s}.npz').read_bytes()).hexdigest()
                   for s in SEEDS}
        RESULT = RESULT/'maps'
        TRAJ = RESULT/'tum'
        TRAJ.mkdir(exist_ok=True, parents=True)
        methods = ('NCC','NIM','STGRL','NCC_FGO','NIM_FGO','STGRL_FGO')
    if implicit:
        RESULT = RESULT / 'implicit'
        TRAJ = RESULT / 'tum'
        TRAJ.mkdir(exist_ok=True, parents=True)
        methods = ('NCC_FGO','STGRL_FGO','NCC_PF_FGO','STGRL_PF_FGO','NIM_FGO')
        digests = {s:hashlib.sha256((RESULT/f'map_{s}.npz').read_bytes()).hexdigest()
                   for s in SEEDS}
    if soft:
        RESULT = RESULT / 'soft'
        TRAJ = RESULT / 'tum'
        TRAJ.mkdir(exist_ok=True)
        methods = ('NCC_FGO','STGRL_FGO','NCC_M5','STGRL_M5')
    if local:
        RESULT = RESULT / 'local'
        TRAJ = RESULT / 'tum'
        TRAJ.mkdir(exist_ok=True)
        methods = tuple(f'M{i}' for i in range(7))
    grouped={};by_run=[]
    for k in TEST:
        raw=np.loadtxt(DATA/'poses'/(k+'.csv'),skiprows=1,delimiter=',')[199::10]
        t=raw[:,0];gt=raw[:,[2,3,-1]]
        ref=pose(t,gt,k+'_ref')
        def add(meth,seed,arr):
            val=errors(t,gt,arr,f'{k}_{meth}_{seed}',ref)
            grouped.setdefault((meth,seed),[]).append(val)
            by_run.append(dict(method=meth,seed=seed,run=k,**metrics(val)))
        for seed in SEEDS:
            if vector:
                with np.load(RESULT/f'{seed}_{k}.npz') as data, np.load(RESULT/f'{seed}_{k}_fgo.npz') as graph:
                    np.testing.assert_array_equal(t, data['timestamp'])
                    np.testing.assert_array_equal(t, graph['timestamp'])
                    for m in sources:
                        np.testing.assert_array_equal(data[m][:,:2], graph[m+'_xy'])
                        add(m+'_FGO',seed,graph[m+'_FGO'])
                        by_run[-1]['fixes'] = int(graph[m+'_accepted'].sum())
                continue
            if ablation:
                with np.load(RESULT/f'{seed}_{k}.npz') as data:
                    np.testing.assert_array_equal(t, data['timestamp'])
                    for method in methods:
                        add(method, seed, data[method])
                continue
            if maps:
                for folder, labels in ((RESULT.parent, ('NCC','STGRL')), (RESULT, ('NIM',))):
                    with np.load(folder/f'{seed}_{k}.npz') as direct, np.load(
                            folder/f'{seed}_{k}_fgo.npz') as graph:
                        for data in (direct,graph):
                            np.testing.assert_array_equal(t, data['timestamp'])
                            if folder == RESULT and data['digest'].item() != digests[seed]:
                                raise ValueError(f'Stale NIM results for {seed} {k}')
                        for label in labels:
                            np.testing.assert_array_equal(direct[label][:,:2], graph[label+'_xy'])
                            add(label, seed, direct[label])
                            by_run[-1]['fixes'] = ''
                            add(label+'_FGO', seed, graph[label+'_FGO'])
                            by_run[-1]['fixes'] = int(graph[label+'_accepted'].sum())
                continue
            if implicit:
                with np.load(RESULT / f'{seed}_{k}.npz') as field, np.load(
                        RESULT.parent / f'{seed}_{k}_fgo.npz') as graph:
                    if field['digest'].item() != digests[seed]:
                        raise ValueError(f'Recompute implicit trajectory for {seed} {k}')
                    for data in (field,graph):
                        np.testing.assert_array_equal(t, data['timestamp'])
                    for method in methods:
                        source = field if method == 'NIM_FGO' else graph
                        add(method, seed, source[method])
                        prefix = '' if method == 'NIM_FGO' else method.removesuffix('FGO')
                        by_run[-1]['fixes'] = int(source[prefix+'accepted'].sum())
                continue
            if soft:
                with np.load(RESULT / f'{seed}_{k}_paths.npz') as paths, \
                     np.load(RESULT.parent / f'{seed}_{k}_fgo.npz') as graph, \
                     np.load(RESULT.parent / f'{seed}_{k}.npz') as raw:
                    for data in (paths, graph, raw):
                        np.testing.assert_array_equal(t, data['timestamp'])
                    for method in ('NCC','STGRL'):
                        np.testing.assert_array_equal(raw[method][:,:2], graph[method+'_xy'])
                    for method in methods:
                        source = paths if method.endswith('_M5') else graph
                        add(method, seed, source[method])
                continue
            if local:
                with np.load(RESULT / f'{seed}_{k}_paths.npz') as z:
                    np.testing.assert_array_equal(t, z['timestamp'])
                    with np.load(RESULT.parent / f'{seed}_{k}_fgo.npz') as original:
                        np.testing.assert_allclose(z['M0'], original['STGRL_FGO'], rtol=0, atol=1e-5)
                    for method in methods:
                        add(method, seed, z[method])
                        row = by_run[-1]
                        row['fixes'] = int(z[method+'_accepted'].sum())
                        row['empty'] = int((z[method+'_count']==0).sum()) if method!='M0' else 0
                continue
            with np.load(RESULT/f'{seed}_{k}.npz') as z:
                if with_graph and any(source not in z for source in sources):
                    raise SystemExit('Run python study/predict.py with the current models first')
                anchors = {m:z[m][:,:2] for m in sources} if with_graph else {}
                np.testing.assert_array_equal(t,z['timestamp'])
                for meth in methods[:2]:
                    add(meth,seed,z[meth])
            if with_graph:
                with np.load(RESULT/f'{seed}_{k}_fgo.npz') as z:
                    if 'STGRL_PF_FGO' not in z or 'NCC_PF_FGO' not in z:
                        raise SystemExit('Recompute all four graph trajectories: docker compose run --rm fgo')
                    for m,xy in anchors.items():
                        np.testing.assert_array_equal(xy,z[m+'_xy'],err_msg='Predictions changed. Run fgo again.')
                    np.testing.assert_array_equal(t,z['timestamp'])
                    for meth in methods[2:]:
                        add(meth,seed,z[meth])
        print('checked',k,flush=True)
    write('by_run',by_run)
    pooled=[]
    for (m,s),v in grouped.items():
        a=[np.concatenate(col) for col in zip(*v)]
        assert list(map(len,a))==[6718,6711,6648]
        pooled.append(dict(method=m,seed=s,**metrics(a)))
    write('per_seed',pooled)
    fields=list(pooled[0])[3:]
    summary=[];routes=[]
    for m in methods:
        for k in (None,*TEST):
            data=[r for r in (pooled if k is None else by_run) if r['method']==m and (k is None or k==r['run'])]
            assert len(data)==3
            row=dict(method=m,run=k or 'all',n=data[0]['n'])
            for key in fields:
                v=np.array([r[key] for r in data])
                row[key]=v.mean();row[key+'_sd']=v.std(ddof=1)
            (summary if k is None else routes).append(row)
    write('summary',summary);write('route_summary',routes)
    write('versions',[{k:version(k) for k in ['evo','numpy','torch','scipy','scikit-learn']}])
if __name__=='__main__':
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--with-graph', action='store_true')
    modes.add_argument('--local', action='store_true')
    modes.add_argument('--soft', action='store_true')
    modes.add_argument('--implicit', action='store_true')
    modes.add_argument('--maps', action='store_true')
    modes.add_argument('--ablation', action='store_true')
    modes.add_argument('--vector', action='store_true')
    args = parser.parse_args()
    main(args.with_graph, args.local, args.soft, args.implicit, args.maps, args.ablation, args.vector)
