"""Build the two vector illustrations for the Russian XeLaTeX report."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
root=Path(__file__).resolve().parents[1]
a=np.load(root/'reference/docker/plot_data.npz')
mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.grid':True,'grid.color':'0.86','grid.linewidth':.45,'axes.axisbelow':True,'pdf.fonttype':42,'xtick.major.size':2,'ytick.major.size':2})
def save(name):
    plt.savefig(root/'tex'/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close()
fig,ax=plt.subplots(figsize=(6.47,1.77))
fig.subplots_adjust(left=.099,right=.68,bottom=.245,top=.95)
x=np.linspace(0,100,1501)
for method,l,c,ls in [('NCC','NCC','#484848',':'),('STGRL','STGRL','#995421','--'),('NCC_PF','NCC + PF','#244c8a','-.'),('STGRL_PF','STGRL + PF','#006759','-')]:
    y=np.mean([np.searchsorted(a[f'{method}_{s}'],x,side='right')/6718*100 for s in (17,42,71)],0)
    ax.plot(x,y,label=l,color=c,ls=ls,lw=1.6)
ax.set(xlim=(0,100),ylim=(0,85),xticks=range(0,101,10),yticks=range(0,81,20))
ax.set_ylabel('Доля оценок, %');ax.set_xlabel('Радиус, м',labelpad=1)
ax.legend(loc='center left',bbox_to_anchor=(1.03,.5),frameon=False)
save('cdf')
fig=plt.figure(figsize=(6.47,2.32))
g=a['RX_ref'];t=a['RX_time']/60
b=fig.add_axes([.66,.215,.32,.635]);b.set_xlabel('Время, мин',labelpad=0);b.set_ylabel('Ошибка, м',labelpad=1);b.set_xlim(0,t[-1]);b.set_ylim(0,320)
for j,(key,label,col) in enumerate([('cold','XY и курс по карте','#ac3b13'),('warm','XY и курс заданы','#006759')]):
    z=a['RX_'+key+'_exclusive']
    ax=fig.add_axes([.075+j*.246,.215,.207,.635])
    ax.plot(g.real,g.imag,c='black',lw=1.8)
    ax.plot(z.real,z.imag,c=col,lw=.9,ls='--' if j==0 else '-')
    ax.set(xlim=(-365,65),ylim=(-335,235),xticks=[-300,-150,0],yticks=[-300,-150,0,150])
    ax.set_aspect('equal',adjustable='box')
    ax.set_title(label,fontsize=8.5,pad=4)
    if j==0:ax.set_ylabel('Y, м',labelpad=1)
    else: ax.tick_params(labelleft=False)
    ax.set_xlabel('X, м',labelpad=0)
    b.plot(t,np.abs(g-z),lw=1,color=col,ls='--' if j==0 else '-')
b.set_title('Ошибка положения',fontsize=10,pad=4)
save('tracks')
