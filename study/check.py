"""Validate the Mag4D input release or the three-seed study output."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('NCC','STGRL','NCC_FGO','STGRL_FGO','NCC_PF_FGO','STGRL_PF_FGO')
METRICS = ('mean_abs_m','median_m','p95_m','within10_pct',
           'ape_rmse_m','rpe1_rmse_m','rpe10_rmse_m')


def check_inputs():
    manifest = ROOT/'study'/'mag4d.sha256'
    files = dict(line.split('  ',1)[::-1] for line in manifest.read_text().splitlines())
    if len(files)!=28:
        raise SystemExit('Invalid checksum manifest')
    errors = []
    for name,digest in files.items():
        path = ROOT/'Mag4D'/name
        if not path.is_file():
            errors.append('Missing '+name)
            continue
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                errors.append('Different SHA256 '+name)
    if errors:
        raise SystemExit('\n'.join(errors+['Check MAG4D_DIR, dataset version and line endings.']))
    print('Mag4D: all 28 CSV files match the reference run.')


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def check_results(maps=False, ablation=False, vector=False):
    folder = ROOT/'study'/'results'
    methods = METHODS
    if vector:
        folder = folder/'vector'
        sources = ('NCC_VECTOR','NIM_VECTOR','STGRL','NCC_VECTOR_PF','STGRL_PF')
        methods = tuple(m+'_FGO' for m in sources)
    if ablation:
        folder = folder/'ablation'
        methods = ('NCC_VECTOR','NCC_SCALAR','NIM_SCALAR','NIM_VECTOR','STGRL')
    if maps:
        folder = folder/'maps'
        methods = ('NCC','NIM','STGRL','NCC_FGO','NIM_FGO','STGRL_FGO')
    rows = read(folder/'per_seed.csv')
    summary = read(folder/'summary.csv')
    if len(rows)!=3*len(methods) or len(summary)!=len(methods):
        raise SystemExit(f'Expected three runs for each of {len(methods)} methods')
    for method in methods:
        runs = [r for r in rows if r['method']==method]
        if sorted(int(r['seed']) for r in runs)!=[17,42,71]:
            raise SystemExit(f'Incorrect seeds for {method}')
        total, = [r for r in summary if r['method']==method]
        if any(int(r['n'])!=6718 for r in runs+[total]):
            raise SystemExit(f'Incorrect coverage for {method}')
        for key in METRICS:
            values = [float(r[key]) for r in runs]
            if not all(math.isfinite(x) and x>=0 for x in values):
                raise SystemExit(f'Invalid {method} {key}')
            for field,value in [(key,mean(values)),(key+'_sd',stdev(values))]:
                if not math.isclose(value,float(total[field]),rel_tol=1e-8,abs_tol=1e-8):
                    raise SystemExit(f'Inconsistent aggregation: {method} {field}')
            print(f'{method:10} {key:15} {mean(values):9.4f} +/- {stdev(values):8.4f}')
    print('Coverage, seeds and aggregation OK.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['inputs','results','maps','ablation','vector'])
    args = parser.parse_args()
    if args.stage == 'inputs':
        check_inputs()
    else:
        check_results(args.stage == 'maps', args.stage == 'ablation', args.stage == 'vector')
