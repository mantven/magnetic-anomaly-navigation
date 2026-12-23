"""Restore validation candidates inside the disposable study container."""
import argparse
import shutil
from experiment import D, load, maps, TRAIN, estimate, run, HERE, threadpool_limits, torch, np
from rank import restore, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=71)
    args = parser.parse_args()
    root = D.parent/'navigation'/str(args.seed)
    out = root/'candidates'/'F8_new.csv'
    if out.exists():
        print('Already exists',out)
        return
    if D.parent.as_posix()!='/work':
        raise SystemExit('Run in the study container')
    for name in ('mag.pt','scale.npz'):
        shutil.copyfile(root/'weights'/name,D/name)
    torch.set_num_threads(3)
    with threadpool_limits(1,user_api='blas'):
        q = load('F8')
        imu = np.load(HERE/'imu'/'F8.npy')
        d = estimate(maps(TRAIN)['new'],q.v,q.t,imu,run(q.t,imu))
        p,_ = score(restore(root/'weights'/'new_full.pt'),d)
    cols = [q.t[199::10]]
    header = ['timestamp']
    for j in range(3):
        cols.extend([*d['pos'][:,j].T,p[:,j]])
        header.extend([f'x{j+1}',f'y{j+1}',f'p10_{j+1}'])
    tmp = out.with_suffix('.tmp')
    np.savetxt(tmp,np.column_stack(cols),delimiter=',',header=','.join(header),comments='',fmt='%.9f')
    tmp.replace(out)
    print(out,len(p))


if __name__=='__main__':
    main()
