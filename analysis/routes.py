"""Descriptive plots only. Read recorded poses and archived metrics."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
P = ROOT/'reference'
FIG = ROOT/'figures'
IDS = 'F1 F4 R5 R7 C2 C6 F8 F9 FN RN C10 CN RX L3'.split()
ORDER = 'F1 F4 F8 F9 FN R5 R7 RN C2 C6 C10 CN RX L3'.split()
parser = argparse.ArgumentParser()
parser.add_argument('--data',type=Path,default=ROOT.parent/'Mag4D')
a = parser.parse_args()


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


split = dict(zip(IDS,read(P/'split.csv'),strict=True))
names = {k:v['run'] for k,v in split.items()}
raw = {k:np.loadtxt(a.data/'poses'/(n+'.csv'),delimiter=',',skiprows=1,usecols=(0,2,3))
       for k,n in names.items()}
xy = {k:v[9::10,1:] for k,v in raw.items()}
ref = np.vstack([v for k,v in xy.items() if split[k]['split']=='train'])
points = np.vstack(list(xy.values()))
lo,hi = points.min(0),points.max(0)
print('Extent',hi-lo)
rows = []
for k in ORDER:
    p = xy[k]
    bank = np.vstack([v for j,v in xy.items() if split[j]['split']=='train' and j!=k])
    d = cKDTree(bank).query(p)[0]
    t = raw[k][:,0]
    rows.append([k,names[k],split[k]['split'],round(t[-1]-t[0],1),
                 round(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()),
                 round(np.linalg.norm(p[-1]-p[0])),round(100*np.mean(d<=5),1)])
    print(rows[-1],np.round(p[[0,-1]]-lo).astype(int).tolist())
with (P/'routes.csv').open('w',newline='',encoding='utf8') as f:
    w = csv.writer(f)
    w.writerow(['id','run','split','duration_s','length_xy_1hz_m','end_to_start_m','within_5m_train_excl_self_pct'])
    w.writerows(rows)

ink='#172c43'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
                     'font.family':'DejaVu Sans','font.size':11})
cmap=LinearSegmentedColormap.from_list('time',['#1745a2','#028b9c','#ef8b22','#bb334c'])
fig,axes=plt.subplots(5,3,figsize=(14,16))
fig.subplots_adjust(left=.04,right=.96,bottom=.025,top=.885,wspace=.12,hspace=.32)
fig.text(.04,.964,'Mag4D   /   14 проходов по кампусу',fontsize=23,weight='bold')
fig.text(.04,.938,'Серым показаны все пути. Цвет меняется от синего в начале записи до красного в конце. Масштаб одинаковый.',fontsize=12)
labels={'train':'карта','validation':'валидация','test':'тест'}
for ax,row in zip(axes.flat,rows):
    k,n,role,sec,length,*_=row
    for v in xy.values():
        ax.plot(*v.T,color='#d6dfe6',lw=1.4)
    p=xy[k]
    line=LineCollection(np.stack((p[:-1],p[1:]),axis=1),cmap=cmap,linewidths=2.3)
    line.set_array(np.linspace(0,1,len(p)-1))
    ax.add_collection(line)
    ax.scatter(*p[0],s=56,color='#1745a2',edgecolor='white',zorder=4)
    ax.scatter(*p[-1],s=36,marker='s',color='#bb334c',edgecolor='white',zorder=5)
    ax.set(xlim=(lo[0]-30,hi[0]+30),ylim=(lo[1]-30,hi[1]+30),aspect='equal')
    ax.axis('off')
    ax.set_title(f'{k}   /   {labels[role]}   /   {length} м',loc='left',size=12,weight='bold')
ax=axes.flat[-1]
ax.axis('off')
ax.text(.05,.8,'Обозначения',weight='bold',size=15)
ax.text(.05,.68,'F    кампус, прямое направление\nR    кампус, обратное направление\nC    круг в обе стороны\nRX  кампус и круг\nL3   библиотека\n\nN    ночная запись (также RX)',va='top',linespacing=1.5)
fig.savefig(FIG/'passes.png',dpi=150)
plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(12,5))
fig.subplots_adjust(left=.06,right=.98,top=.77,bottom=.17,wspace=.33)
fig.text(.06,.91,'Три участка крупным планом',size=19,weight='bold')
for ax,(k,title) in zip(axes,[('C10','C10   /   кольцо'),('RX','RX   /   тот же участок'),('L3','L3   /   библиотека')]):
    center=xy['C10'][xy['C10'][:,1].argmin()] if k!='L3' else xy[k].mean(0)
    for v in xy.values():
        ax.plot(*(v-center).T,color='#d6dfe6',lw=1.5)
    p=xy[k]-center
    line=LineCollection(np.stack((p[:-1],p[1:]),axis=1),cmap=cmap,linewidths=2.4)
    line.set_array(np.linspace(0,1,len(p)-1))
    ax.add_collection(line)
    ax.set(xlim=(-46,46),ylim=(-35,57),aspect='equal',xlabel='X, м',ylabel='Y, м')
    ax.set_title(title,loc='left',size=12,weight='bold')
    ax.grid(alpha=.18)
fig.text(.06,.045,'C10 и RX показаны в одних координатах. Для L3 начало координат перенесено к библиотеке.',size=10)
fig.savefig(FIG/'details.png',dpi=150)
plt.close(fig)

metrics=read(P/'docker'/'study_route_summary.csv')
test=IDS[7:]
fig,axes=plt.subplots(1,2,figsize=(12,5))
fig.subplots_adjust(left=.07,right=.97,top=.74,bottom=.12,wspace=.21)
fig.text(.07,.92,'Как меняется ошибка от прохода к проходу',size=19,weight='bold')
for j,(method,color) in enumerate([('NCC_PF','#b15b24'),('STGRL_PF','#12678b')]):
    fig.text(.07+.22*j,.84,method.replace('_',' + '),color=color,weight='bold',size=12)
    data={r['run']:r for r in metrics if r['method']==method}
    for ax,key,title in zip(axes,['median_m','ape_rmse_m'],['Медиана, м','APE RMSE, м']):
        x=np.array([float(data[names[k]][key]) for k in test])
        sd=np.array([float(data[names[k]][key+'_sd']) for k in test])
        ax.errorbar(x,np.arange(7)+.18*j-.09,xerr=sd,fmt='o',capsize=3,color=color)
        ax.set_yticks(range(7),test)
        ax.set_title(title,loc='left',weight='bold')
        ax.grid(axis='x',alpha=.2)
        ax.spines[:].set_visible(False)
for ax in axes:
    ax.invert_yaxis()
    ax.set_xlim(left=min(0,ax.get_xlim()[0]))
fig.text(.07,.035,'Точка — среднее по трём запускам. Отрезок — одно выборочное стандартное отклонение.',size=10)
fig.savefig(FIG/'pass_errors.png',dpi=160)
