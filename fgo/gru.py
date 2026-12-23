"""Learn a scalar multiplier for differential magnetic covariance on CPU."""
import argparse
import json
from pathlib import Path
import numpy as np
import gtsam as gt
import torch
from torch import nn
from .field import FieldMap, build_field

OUT = Path(__file__).resolve().parents[1]/'output'
H = 10


def features(stamps,mag,imu):
    # Each row ends at its own timestamp, including the last available IMU sample.
    ends = np.searchsorted(imu[:,0],stamps,side='right')
    x = np.zeros((len(stamps),10))
    for k in range(1,len(stamps)):
        a = imu[ends[k-1]:ends[k],1:]
        if not len(a):
            raise ValueError('Missing IMU interval')
        d = mag[k]-mag[k-1]
        x[k] = np.r_[d,np.linalg.norm(d),a[:,:3].mean(0),
                     np.linalg.norm(a[:,:3].std(0)),np.linalg.norm(a[:,3:].std(0)),
                     np.linalg.norm(a[:,3:],axis=1).std()]
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite GRU features')
    return x


def example(x,k,g,s):
    if k<H:
        raise ValueError('Short GRU history')
    return np.column_stack((x[k-H+1:k+1],np.tile([g,s],(H,1))))


class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(12,32,batch_first=True)
        self.head = nn.Linear(32,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self,x):
        _,h = self.gru(x)
        return torch.exp(self.head(h[-1]).flatten().clamp(-0.693147,2.302585))


def loss(alpha,y):
    # y = squared norm of the 3D error divided by baseline variance.
    return .5*(y/alpha+3*alpha.log()).mean()


def samples(run):
    from repeatability.common import load
    r = load(run)
    field = FieldMap.from_train(exclude=run)
    imu = np.load(OUT/'imu'/f'{run}.npy',allow_pickle=False)
    mag = r.v[9::10]
    x = features(r.t[9::10],mag,imu)
    origin = r.xy[9]
    poses = [gt.Pose3(gt.Rot3(R),np.r_[p-origin,0.])
             for p,R in zip(r.xy[9::10],r.rot[9::10])]
    inputs,targets = [],[]
    for k in range(19,len(mag)):
        _,(status,g,s,e) = build_field(k,'delta',field,origin,poses[k-1],
                                      poses[k],mag,np.zeros(3))
        if status=='used':
            inputs.append(example(x,k,g,s))
            targets.append((e/s)**2)
    print(run,'accepted pairs',len(inputs),flush=True)
    if not inputs:
        raise ValueError(f'No map support for {run}')
    return tuple(torch.as_tensor(np.asarray(a),dtype=torch.float32) for a in (inputs,targets))


def folder(seed):
    return OUT/'fgo'/f'gru_{seed}'


def normalize(x,mean,std):
    return ((x-mean)/std).clamp(-6,6)


def predictor(seed):
    data = torch.load(folder(seed)/'model.pt',map_location='cpu',weights_only=True)
    model = Scale()
    model.load_state_dict(data['weights'])
    model.eval()

    @torch.no_grad()
    def predict(x,k,g,s):
        u = torch.tensor(example(x,k,g,s),dtype=torch.float32)[None]
        return model(normalize(u,data['mean'],data['std'])).item()
    return predict


def main():
    from repeatability.common import TRAIN, TEST
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--epochs',type=int,default=30)
    args = parser.parse_args()
    path = folder(args.seed)
    if args.seed<0 or args.epochs<1 or path.exists():
        parser.error('Use nonnegative seed, positive epochs and a new output directory')
    if set(TRAIN)&set(TEST) or 'F8' in TRAIN+TEST:
        raise ValueError('Invalid split')
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    x,y = [torch.cat(a) for a in zip(*(samples(run) for run in TRAIN))]
    v,z = samples('F8')
    mean = x.mean((0,1))
    std = x.std((0,1)).clamp_min(1e-5)
    x,v = normalize(x,mean,std),normalize(v,mean,std)
    net = Scale()
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    history = []
    best = float('inf')
    for epoch in range(args.epochs+1):
        # Epoch zero is the unmodified baseline and may win validation.
        if epoch:
            net.train()
            for ii in torch.randperm(len(x)).split(128):
                opt.zero_grad()
                loss(net(x[ii]),y[ii]).backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
        net.eval()
        with torch.no_grad():
            a = net(v)
            val = loss(a,z).item()
            if not np.isfinite(val):
                raise ArithmeticError('Nonfinite validation loss')
            history.append(dict(epoch=epoch,nll=val,median_alpha=a.median().item()))
            print(history[-1],flush=True)
            if val<best:
                best,best_epoch = val,epoch
                weights = {k:t.clone() for k,t in net.state_dict().items()}
    path.mkdir(parents=True,exist_ok=False)
    torch.save(dict(weights=weights,mean=mean,std=std),path/'model.pt')
    report = dict(**vars(args),train=TRAIN,validation='F8',train_rows=len(y),
                  validation_rows=len(z),best_epoch=best_epoch,history=history)
    (path/'training.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(path,'best epoch',best_epoch,'validation NLL',best)


if __name__=='__main__':
    main()
