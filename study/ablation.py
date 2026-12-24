"""Compare five matchers on the same candidate windows, without inertial fusion."""
import joblib
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from fit import D, SEEDS
from data import DATA, TRAIN, VALID, TEST, windows, robust_raw, normalize, features
from implicit import train
from maps import profiles
from network import Encoder, embed
from predict import query, ncc
from train import search


def recording(route):
    pose = np.loadtxt(DATA/'poses'/f'{route}.csv', delimiter=',', skiprows=1)
    mag = np.loadtxt(DATA/'mag_datas'/f'{route}.csv', delimiter=',', skiprows=1)
    np.testing.assert_array_equal(pose[:,0], mag[:,0])
    rotation = Rotation.from_quat(pose[:,5:9])
    return pose, mag[:,4:8], rotation


def targets(record):
    pose, mag, rotation = record
    return pose[:,2:4], rotation.apply(mag[:,:3])


def vector_profiles(model, records):
    profiles_by_route = []
    for pose, _, rotation in records:
        phase = (pose[:,2:4]-model['center']) @ model['wave']
        encoded = np.column_stack((np.sin(phase), np.cos(phase)))
        hidden = np.tanh(encoded @ model['w'].T + model['b'])
        world = hidden @ model['out'] + model['offset']
        body = rotation.inv().apply(world)
        channels = np.column_stack((body, np.linalg.norm(body, axis=1)))
        profiles_by_route.append(windows(channels)[0])
    return ncc(np.vstack(profiles_by_route))


def main():
    torch.set_num_threads(2)
    root = D/'results'
    folder = root/'ablation'
    folder.mkdir(exist_ok=True)
    records = [recording(route) for route in TRAIN]
    points, fields = zip(*(targets(r) for r in records))
    xy, world = np.vstack(points), np.vstack(fields)
    vx, vy = targets(recording(VALID[0]))
    measured = np.vstack([windows(mag)[0] for _,mag,_ in records])
    banks = {'NCC_VECTOR':ncc(measured), 'NCC_SCALAR':ncc(measured[:,:,3:4])}
    for seed in SEEDS:
        with np.load(root/'implicit'/f'map_{seed}.npz') as scalar:
            np.testing.assert_array_equal(scalar['xy'], xy)
            banks['NIM_SCALAR'], poses = profiles(scalar)
        train(seed, xy, world, vx, vy, folder)
        with np.load(folder/f'map_{seed}.npz') as vector:
            banks['NIM_VECTOR'] = vector_profiles(vector, records)
        base = D/'models'/str(seed)/'robust'
        forest = joblib.load(base/'forest.joblib')
        forest.n_jobs = 1
        net = Encoder(8)
        net.load_state_dict(torch.load(base/'encoder.pt', map_location='cpu', weights_only=True))
        with np.load(base/'map.npz') as data:
            np.testing.assert_array_equal(poses[:,:2], data['xy'])
            cells = data['cells']
            banks['STGRL'] = data['bank']
            for route in TEST:
                times, raw = query(route)
                x = normalize(robust_raw(raw), data['mean'], data['scale'])
                prob = forest.predict_proba(features(x))
                top = np.argsort(-prob, axis=1, kind='stable')[:,:3]
                scalar_query = ncc(raw[:,:,3:4])
                vector_query = ncc(raw)
                queries = {'NCC_VECTOR':vector_query, 'NIM_VECTOR':vector_query,
                           'NCC_SCALAR':scalar_query, 'NIM_SCALAR':scalar_query,
                           'STGRL':embed(net,x)}
                output = dict(timestamp=times, cells=top)
                for method, bank in banks.items():
                    idx, _ = search(queries[method], bank, cells, top)
                    output[method] = poses[idx]
                tmp = folder/f'{seed}_{route}.tmp.npz'
                np.savez(tmp, **output)
                tmp.replace(folder/f'{seed}_{route}.npz')
                print(seed, route, len(times), flush=True)


if __name__ == '__main__':
    main()
