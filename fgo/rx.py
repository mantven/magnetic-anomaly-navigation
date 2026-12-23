"""Plot RX from saved runs only. Never rerun navigation."""
import argparse
import csv
from io import BytesIO
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from repeatability.common import DATA,names
from .run import OUTPUT

COLORS = dict(C='#1565ab',F='#d44c26',G='#97388f',H='#00866f',I='#997000',J='#303753')


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=71)
    parser.add_argument('--gru-seed',type=int,default=71)
    parser.add_argument('--start',choices=['warm','cold'],default='warm')
    parser.add_argument('--lag',type=int,default=20)
    parser.add_argument('--track',choices=['live','delayed'],default='live')
    args = parser.parse_args(argv)
    base = OUTPUT/'fgo'
    tag = f'{args.seed}_{args.start}_lag{args.lag}_RX'
    txy = np.loadtxt(DATA/'poses'/(names['RX']+'.csv'),skiprows=1,delimiter=',',
                     usecols=(0,2,3))[199::10]
    t = txy[:,0]-txy[0,0]
    origin = txy[0,1:]
    truth = txy[:,1:]-origin
    routes,logs = {},{}
    mask = np.ones(len(t),bool)
    for name in COLORS:
        suffix = {'C':'','F':f'_gru{args.gru_seed}'}.get(name,'_'+name)
        path = base/(tag+'_field-delta'+suffix)
        if not (path/'summary.csv').exists():
            print('Missing',name,path)
            continue
        with (path/'trajectory.csv').open(encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        def col(key):
            return np.array([float(r.get(key) or 'nan') for r in rows])
        np.testing.assert_allclose(col('timestamp'),txy[:,0],rtol=0,atol=1e-5)
        p = np.column_stack([col(args.track+'_'+axis) for axis in 'xy'])-origin
        mask &= (col('scored')==1)&np.isfinite(p).all(axis=1)
        routes[name] = p
        logs[name] = (col('field_alpha'),col('field_nis'))
    if 'C' not in routes or len(routes)<2 or not mask.any():
        raise SystemExit('Need RX fixed delta C and another completed run on common timestamps')
    out = base/'plots'/(tag+'_'+args.track+'_gru'+str(args.gru_seed)+'_'+''.join(routes))
    original = out
    version = 1
    while True:
        try:
            out.mkdir(parents=True,exist_ok=False)
            break
        except FileExistsError:
            version += 1
            out = original.with_name(f'{original.name}_v{version}')
    def save(fig,name):
        try:
            with BytesIO() as data:
                fig.savefig(data,format='png',dpi=200,bbox_inches='tight')
                with (out/(name+'.png')).open('xb') as dest:
                    dest.write(data.getbuffer())
        finally:
            plt.close(fig)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes = plt.subplots(2,1,figsize=(13,7),sharex=True,layout='constrained')
    errors = {}
    for key,p in routes.items():
        p[~mask] = np.nan
        e = np.linalg.norm(p-truth,axis=1)
        errors[key] = e
        axes[0].plot(t,e,color=COLORS[key],lw=1.3,label=f'{key}   {np.nanmean(e**2)**.5:.2f} м')
        if key!='C':
            axes[1].plot(t,np.linalg.norm(p-routes['C'],axis=1),color=COLORS[key],label=key,lw=1.3)
    initial = 'начальные XY и курс заданы' if args.start=='warm' else 'начальные XY и курс не заданы'
    track = 'текущая оценка' if args.track=='live' else 'со сглаживанием'
    axes[0].set_title(f'RX   /   {initial}   /   {track}      •      APE RMSE на {mask.sum()} общих отсчётах')
    axes[0].set_ylabel('Ошибка положения, м')
    axes[1].set_ylabel('Расстояние до оценки C, м')
    axes[1].set_xlabel('Время от первой эпохи, с')
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(ncol=3)
    save(fig,'errors')
    fig,axes = plt.subplots((len(routes)+1)//2,2,figsize=(12,4*((len(routes)+1)//2)),
                            squeeze=False,sharex=True,sharey=True,layout='constrained')
    for ax,key in zip(axes.flat,routes):
        p = routes[key]
        i = np.nanargmax(errors[key])
        ax.plot(*np.where(mask[:,None],truth,np.nan).T,color='#19232d',lw=2,label='Эталон')
        ax.plot(*p.T,color=COLORS[key],lw=1.25,label=key)
        ax.plot(*np.stack([truth[i],p[i]]).T,'k--',lw=1)
        ax.scatter(*p[i],color=COLORS[key],s=28)
        ax.set_title(f'{key}   /   максимум {errors[key][i]:.1f} м при t = {t[i]:.0f} с')
        ax.set_aspect('equal',adjustable='box')
        ax.legend()
        ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(routes):]:
        ax.remove()
    fig.supxlabel('Локальная X, м')
    fig.supylabel('Локальная Y, м')
    save(fig,'trajectories')
    if 'F' in logs or 'J' in logs:
        fig,axes = plt.subplots(2,1,figsize=(13,6),sharex=True,layout='constrained')
        for key in ('F','J'):
            if key not in logs:
                continue
            a,nis = logs[key]
            axes[0].scatter(t[mask],a[mask],s=9,color=COLORS[key],label=key)
            axes[1].plot(t,errors[key]-errors['C'],color=COLORS[key],label=key)
        axes[0].axhline(1,color='grey',ls='--')
        axes[0].set_yscale('log')
        axes[0].set_ylabel('Множитель ковариации α')
        axes[1].axhline(0,color='grey',ls='--')
        axes[1].set_ylabel('Разность ошибок с C, м')
        axes[1].set_xlabel('Время от первой эпохи, с')
        for ax in axes:
            ax.legend()
            ax.grid(alpha=.2)
        save(fig,'weights')
    with (out/'comparison.csv').open('w',newline='',encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['method','n','mae','median','ape_rmse','p95','max','max_time_s','first_10m_from_C_s'])
        for key,e in errors.items():
            idx = np.flatnonzero(np.linalg.norm(routes[key]-routes['C'],axis=1)>10)
            v = e[mask]
            writer.writerow([key,len(v),v.mean(),np.median(v),np.sqrt(np.mean(v*v)),np.percentile(v,95),
                             v.max(),t[np.nanargmax(e)],t[idx[0]] if len(idx) else ''])
    print(out)


if __name__=='__main__':
    main()
