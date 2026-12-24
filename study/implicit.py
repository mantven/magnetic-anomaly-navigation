"""Fit a scalar field on training passes. Export plain arrays for GTSAM."""
import numpy as np
import torch
from torch import nn
from fit import D, SEEDS
from data import DATA, TRAIN, VALID


def samples(route):
    mag = np.loadtxt(DATA/'mag_datas'/f'{route}.csv', delimiter=',', skiprows=1)
    pose = np.loadtxt(DATA/'poses'/f'{route}.csv', delimiter=',', skiprows=1)
    np.testing.assert_array_equal(mag[:,0], pose[:,0])
    return pose[:,2:4], mag[:,7]


def train(seed, xy, field, vx, vy, folder):
    torch.manual_seed(seed)
    center = xy.mean(axis=0)
    vector = field.ndim == 2
    channels = field.shape[1] if vector else 1
    offset = np.median(field, axis=0)
    scale = np.maximum(np.std(field, axis=0), 1e-6)
    # Random plane waves with wavelengths from 4 to 256 metres.
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2*np.pi, 96)
    wave = np.stack([np.cos(angles), np.sin(angles)])
    wave *= 2*np.pi / np.exp(rng.uniform(np.log(4), np.log(256), len(angles)))

    def features(points):
        phase = (points-center) @ wave
        return torch.tensor(np.hstack([np.sin(phase), np.cos(phase)]), dtype=torch.float32)

    x, valid = features(xy), features(vx)
    target = torch.tensor((field-offset)/scale, dtype=torch.float32).reshape(-1,channels)
    model = nn.Sequential(nn.Linear(x.shape[1],64), nn.Tanh(), nn.Linear(64,channels))
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    best = float('inf')
    for epoch in range(1,41):
        for idx in torch.randperm(len(x)).split(1024):
            loss = nn.functional.smooth_l1_loss(model(x[idx]),target[idx],beta=.3)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            residual = model(valid).numpy()*scale + offset - vy.reshape(-1,channels)
            mae = np.abs(residual).mean()
            if mae < best:
                best = mae
                params = dict(center=center, wave=wave, xy=xy, epoch=epoch, mae=mae,
                              sigma=max(np.sqrt(np.mean(residual**2)),1e-3),
                              w=model[0].weight.numpy().astype(float),
                              b=model[0].bias.numpy().astype(float),
                              out=(model[2].weight.numpy().astype(float).T*scale).squeeze(),
                              offset=(model[2].bias.numpy().astype(float)*scale+offset).squeeze())
    if not np.isfinite(best):
        raise ValueError('Non-finite validation error')
    tmp = folder/f'map_{seed}.tmp.npz'
    np.savez(tmp, **params)
    tmp.replace(folder/f'map_{seed}.npz')
    print(seed, 'epoch',params['epoch'],'F8 MAE',best,'sigma',params['sigma'],flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    folder = D/'results'/'implicit'
    folder.mkdir(parents=True, exist_ok=True)
    points, values = zip(*(samples(route) for route in TRAIN))
    vx, vy = samples(VALID[0])
    for seed in SEEDS:
        train(seed, np.vstack(points), np.concatenate(values), vx, vy, folder)
