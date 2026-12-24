"""Match measured scalar windows to profiles sampled from the implicit map."""
import hashlib
import joblib
import numpy as np
from fit import D, SEEDS
from data import TRAIN, TEST, DATA, windows, robust_raw, normalize, features
from predict import query, ncc
from train import search


def profiles(model):
    """Keep routes separate so a 20-second profile never crosses a route boundary."""
    bank, poses = [], []
    for route in TRAIN:
        pose = np.loadtxt(DATA/'poses'/f'{route}.csv', delimiter=',', skiprows=1)
        phase = (pose[:,2:4] - model['center']) @ model['wave']
        encoded = np.column_stack((np.sin(phase), np.cos(phase)))
        hidden = np.tanh(encoded @ model['w'].T + model['b'])
        field = hidden @ model['out'] + model['offset']
        # Same 200-sample window, step 10 and block size 5 as the query.
        blocks, end = windows(field[:,None])
        bank.append(ncc(blocks))
        poses.append(pose[end][:,[2,3,-1]])
    return np.vstack(bank), np.vstack(poses)


def main():
    results = D/'results'
    folder = results/'maps'
    folder.mkdir(exist_ok=True)
    for seed in SEEDS:
        source = results/'implicit'/f'map_{seed}.npz'
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        with np.load(source) as model:
            bank, poses = profiles(model)
        base = D/'models'/str(seed)/'robust'
        forest = joblib.load(base/'forest.joblib')
        forest.n_jobs = 1
        with np.load(base/'map.npz') as data:
            np.testing.assert_array_equal(poses[:,:2], data['xy'])
            cells = data['cells']
            for route in TEST:
                times, raw = query(route)
                x = normalize(robust_raw(raw), data['mean'], data['scale'])
                prob = forest.predict_proba(features(x))
                top = np.argsort(-prob, axis=1, kind='stable')[:,:3]
                idx, _ = search(ncc(raw[:,:,3:4]), bank, cells, top)
                with np.load(results/f'{seed}_{route}.npz') as original:
                    np.testing.assert_array_equal(times, original['timestamp'])
                    baseline, _ = search(ncc(robust_raw(raw)), ncc(data['raw']), cells, top)
                    np.testing.assert_array_equal(poses[baseline,:2], original['NCC'][:,:2])
                tmp = folder/f'{seed}_{route}.tmp.npz'
                np.savez(tmp, timestamp=times, NIM=poses[idx], digest=digest)
                tmp.replace(folder/f'{seed}_{route}.npz')
                print(seed, route, len(times), flush=True)


if __name__ == '__main__':
    main()
