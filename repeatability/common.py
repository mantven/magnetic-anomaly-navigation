import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.spatial import cKDTree
from datetime import datetime, timezone
from types import SimpleNamespace
import csv
BASE=Path(__file__).resolve().parent
DATA=BASE.parent/'Mag4D'
OUT=BASE/'results'
OUT.mkdir(exist_ok=True)
names={'F1':'campus_day_fwd_01','F4':'campus_day_fwd_04','F8':'campus_day_fwd_08','F9':'campus_day_fwd_09',
'FN':'campus_night_fwd_00','R5':'campus_day_rev_05','R7':'campus_day_rev_07','RN':'campus_night_rev_11','RX':'campus_circle_night_rev_12',
'C2':'circle_day_fwd_rev_02','C6':'circle_day_fwd_rev_06','C10':'circle_day_fwd_rev_10','CN':'circle_night_fwd_rev_00','L3':'library_day_fwd_03'}
TRAIN=['F1','F4','R5','R7','C2','C6']
TEST=['F9','FN','RN','C10','CN','RX','L3']
def write(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def load(k):
    m,p=[np.loadtxt(DATA/f/(names[k]+'.csv'),skiprows=1,delimiter=',') for f in ('mag_datas','poses')]
    assert np.array_equal(m[:,0],p[:,0]) and np.isfinite(m).all() and np.isfinite(p).all()
    xy=p[:,2:4]
    dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(smooth(xy,3,axis=0),axis=0),axis=1))]
    rot=Rotation.from_quat(p[:,5:9]).as_matrix()
    return SimpleNamespace(t=m[:,0],v=m[:,4:7],F=m[:,7],xy=xy,d=dist,rot=rot,yaw=p[:,-1],z=p[:,4])
def calib(r):
    # Estimate bias + fixed world field from rotations, with robust weights
    n=len(r.t)
    H=np.concatenate((np.broadcast_to(np.eye(3),(n,3,3)),r.rot.transpose(0,2,1)),axis=2)
    y=r.v.copy()
    weight=np.ones(n)
    for _ in range(5):
        h=H*weight[:,None,None]
        fit=np.linalg.lstsq(h.reshape(-1,6),(y*weight[:,None]).ravel(),rcond=None)[0]
        resid=y-H@fit
        weight=np.minimum(1,4/np.maximum(np.linalg.norm(resid,axis=1),.01))**.5
    return fit,np.einsum('ijk,ik->ij',r.rot,y-fit[:3])
if __name__=='__main__':
    for k in names:
        r=load(k);fit,w=calib(r)
        print(k,datetime.fromtimestamp(r.t[0],timezone.utc).strftime('%m-%d %H:%M'),int(r.d[-1]),np.round(fit,1),np.round(w.std(0),1),np.round(np.std(np.linalg.norm(w,axis=1)),2))

