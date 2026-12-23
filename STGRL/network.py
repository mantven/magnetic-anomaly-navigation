import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from scipy.spatial import cKDTree

class Encoder(nn.Module):
    """Both branches share this module including the position embeddings."""
    def __init__(self, channels):
        super().__init__()
        self.stem=nn.Conv1d(channels,48,4,stride=2,padding=1)
        self.pos=nn.Parameter(torch.randn(1,20,48)*.04)
        layer=nn.TransformerEncoderLayer(48,4,96,.1,activation='gelu',batch_first=True)
        self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.Linear(48*5,96),nn.GELU(),nn.Linear(96,64))

    def forward(self,x):
        z=self.encoder(self.stem(x.transpose(1,2)).transpose(1,2)+self.pos)
        z=z.reshape(len(x),5,4,48).mean(2).flatten(1)
        return F.normalize(self.head(z),dim=1)

@torch.no_grad()
def embed(net,x):
    net.eval()
    return torch.cat([net(batch) for batch in torch.from_numpy(x).split(256)]).numpy()

def pairs(runs):
    offsets=np.cumsum([0]+[len(r.x) for r in runs])
    pairs=[]
    for i,j in [(0,1),(2,3),(4,5)]:
        for a,b in [(i,j),(j,i)]:
            distance,idx=cKDTree(runs[b].xy).query(runs[a].xy)
            keep=np.flatnonzero(distance<=5)
            pairs.extend(zip(keep+offsets[a],idx[keep]+offsets[b]))
    return np.array(pairs)

def loss_fn(net,x,xy,batch):
    a,b=batch.T
    z1,z2=net(x[a]),net(x[b])
    score=z1@z2.T/.07
    # Nearby off-diagonal locations are ambiguous, not negative examples.
    ignore=torch.cdist(xy[a],xy[b])<15
    ignore.fill_diagonal_(False)
    score=score.masked_fill(ignore,-1e4)
    target=torch.arange(len(batch))
    return (F.cross_entropy(score,target)+F.cross_entropy(score.T,target))/2
