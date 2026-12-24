"""Apply the same graph to the preserved NCC and STGRL predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
from repeatability.common import DATA, TEST, names
from .engine import solve

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'study'/'results'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--vector', action='store_true')
    modes.add_argument('--maps',action='store_true',help='Use matched NIM positions in the common graph')
    modes.add_argument('--implicit',action='store_true',help='Direct neural magnetic map factor')
    modes.add_argument('--soft', action='store_true', help='Compare NCC and STGRL with M5')
    modes.add_argument('--local',action='store_true',help='Run M0 through M6')
    parser.add_argument('--run',choices=['all',*TEST],default='all')
    parser.add_argument('--seed',type=int,choices=[17,42,71],nargs='+',default=[17,42,71])
    args = parser.parse_args()
    settings = json.loads((ROOT/'fgo'/'settings.json').read_text())
    for name in TEST if args.run=='all' else [args.run]:
        route = names[name]
        imu = np.load(ROOT/'fusion'/'imu'/f'{name}.npy',allow_pickle=False)
        times = np.loadtxt(DATA/'mag_datas'/f'{route}.csv',skiprows=1,delimiter=',',usecols=0)
        first = np.loadtxt(DATA/'poses'/f'{route}.csv',skiprows=10,max_rows=1,delimiter=',')
        start = (first[2:4],first[-1])
        for seed in args.seed:
            if args.maps:
                folder = RESULT/'maps'
                with np.load(folder/f'{seed}_{route}.npz') as data:
                    np.testing.assert_array_equal(times[199::10], data['timestamp'])
                    anchors = data['NIM'][:,:2]
                    path, nis, used = solve(times,imu,anchors,start,**settings)
                    tmp = folder/f'{seed}_{route}_fgo.tmp.npz'
                    np.savez(tmp, timestamp=data['timestamp'], NIM_FGO=path, NIM_xy=anchors,
                             NIM_nis=nis, NIM_accepted=used, digest=data['digest'])
                    tmp.replace(folder/f'{seed}_{route}_fgo.npz')
                    print(seed, name, 'NIM_FGO', int(used.sum()), len(used), flush=True)
                continue
            if args.implicit:
                from .implicit import run
                run(RESULT/'implicit', seed, route, DATA/'mag_datas'/f'{route}.csv',
                    times, imu, start, settings)
                continue
            if args.local or args.soft:
                from .local import compare
                folder = RESULT / 'local'
                with np.load(folder / f'{seed}_{route}.npz') as data:
                    np.testing.assert_array_equal(times[199::10], data['timestamp'])
                    results = compare(data, times, imu, start, settings, seed, name, soft=args.soft)
                if args.soft:
                    folder = RESULT / "soft"
                    folder.mkdir(exist_ok=True)
                tmp = folder / f'{seed}_{route}_paths.tmp.npz'
                np.savez(tmp, **results)
                tmp.replace(folder / f'{seed}_{route}_paths.npz')
                continue
            folder = RESULT/'vector' if args.vector else RESULT
            sources = (('NCC_VECTOR','NIM_VECTOR','STGRL','NCC_VECTOR_PF','STGRL_PF')
                       if args.vector else ('NCC','STGRL','NCC_PF','STGRL_PF'))
            with np.load(folder/f'{seed}_{route}.npz',allow_pickle=False) as data:
                np.testing.assert_array_equal(times[199::10],data['timestamp'])
                outputs = {'timestamp':data['timestamp']}
                for method in sources:
                    if method not in data:
                        raise SystemExit('Missing PF anchors. Run python study/predict.py first.')
                    outputs[method+'_xy'] = data[method][:,:2]
                    path,nis,accepted = solve(times,imu,data[method][:,:2],start,**settings)
                    outputs.update({f'{method}_FGO':path,f'{method}_nis':nis,
                                    f'{method}_accepted':accepted})
                    print(seed,name,method,int(accepted.sum()),len(accepted),flush=True)
            out = folder/f'{seed}_{route}_fgo.npz'
            tmp = out.with_suffix('.tmp.npz')
            np.savez(tmp,**outputs)
            tmp.replace(out)


if __name__=='__main__':
    main()
