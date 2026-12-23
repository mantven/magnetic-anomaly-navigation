"""Resume the fixed-association controls. Skip completed trajectories."""
import argparse
import csv
from .run import main as replay_main, OUTPUT, TEST
from .rx import main as plot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=71)
    parser.add_argument('--start',choices=['warm','cold','both'],default='both')
    parser.add_argument('--rx-only',action='store_true')
    args = parser.parse_args()
    starts = ['warm','cold'] if args.start=='both' else [args.start]
    for start in starts:
        for mode in 'CGHIJ':
            suffix = '' if mode=='C' else '_'+mode
            missing = []
            for run in (['RX'] if args.rx_only else TEST):
                path = OUTPUT/'fgo'/f'{args.seed}_{start}_lag20_{run}_field-delta{suffix}'
                if not path.exists():
                    missing.append(run)
                    continue
                try:
                    with (path/'summary.csv').open() as f:
                        done = list(csv.DictReader(f))
                    with (path/'trajectory.csv').open() as f:
                        count = sum(1 for _ in csv.DictReader(f))
                    if (len(done)!=3 or not count or count!=int(done[0]['total_rows'])):
                        raise ValueError('incomplete')
                except (OSError,ValueError,KeyError) as err:
                    raise SystemExit(f'Check incomplete folder before resuming: {path}') from err
            print(start,mode,'remaining',missing,flush=True)
            for run in (['all'] if missing==list(TEST) else missing):
                cmd = ['--seed',str(args.seed),'--start',start,'--run',run,'--field','delta']
                if mode!='C':
                    cmd += ['--experiment',mode]
                replay_main(cmd)
    # Finish navigation for both starts before attempting any PNG exports.
    for start in starts:
        for track in ('live','delayed'):
            plot(['--seed',str(args.seed),'--gru-seed',str(args.seed),'--start',start,'--track',track])


if __name__=='__main__':
    main()
