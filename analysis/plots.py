"""Render publication figures from the archived snapshot, without Mag4D."""
from archive import REF, ROOT, MAP, BANK, SINGLE, SEEDS, RUNS, read
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

D=ROOT/'figures'
D.mkdir(exist_ok=True)
data=np.load(REF/'plot_data.npz')
summary={r['method']:r for r in read(REF/'summary.csv')}
ink='#152F46'; gray='#50677B'; teal='#007C75'; orange='#C44C24'; blue='#3063B5'; grid='#DFE7EC'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':gray,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'xtick.color':gray,'ytick.color':gray,'xtick.major.size':0,'ytick.major.size':0,
    'axes.axisbelow':True,'grid.color':grid,'grid.linewidth':.8,'pdf.fonttype':42})
def fmt(x,n=1):return f'{float(x):.{n}f}'.replace('.',',')
def page(num,title,subtitle):
    fig=plt.figure(figsize=(14,8.4))
    fig.text(.055,.939,'MAG4D    /    НАВИГАЦИЯ НАЗЕМНОГО РОБОТА',color=teal,weight='bold',size=10)
    fig.text(.945,.939,f'{num:02d}   /   05',ha='right',color=gray,weight='bold',size=10)
    fig.text(.055,.862,title,weight='bold',size=23)
    fig.text(.055,.815,subtitle,size=12,color=gray)
    return fig
def save(fig,name,foot):
    fig.text(.055,.038,foot,size=10,color=gray)
    fig.savefig(D/(name+'.png'),dpi=175)
    pdf.savefig(fig)
    plt.close(fig)
def label(ax,s):
    ax.set_title(s,loc='left',size=13,color=ink,weight='bold',pad=13)
def legend(fig,items,y=.75):
    fig.legend([Line2D([],[],color=c,lw=3) for _,c in items],[s for s,_ in items],
               loc='center left',bbox_to_anchor=(.048,y),frameon=False,ncol=len(items),columnspacing=2)
def comparison():
    fig=page(1,'Сравнение методов локализации','Семь проходов  /  6 718 оценок на запуск  /  среднее по трём запускам ± одно стандартное отклонение')
    order=MAP+('single_cold','cold','cold_exclusive','single_warm','warm','warm_exclusive')
    names=['NCC','STGRL','NCC + PF','STGRL + PF']+['Один ESKF','Три ESKF','Три ESKF · exclusive']*2
    yy=[0,1,2,3,5,6,7,9,10,11]
    for j,(field,title) in enumerate([('median_m','Медиана, м'),('mean_abs_m','Средняя ошибка, м'),('p95_m','95-й процентиль, м')]):
        a=fig.add_axes([.235+.245*j,.156,.148,.547])
        a.set_xscale('log');a.set_xlim(3,650);a.set_ylim(11.65,-.7)
        a.set_xticks([5,20,100,500],['5','20','100','500']);a.minorticks_off();a.grid(axis='x')
        a.set_yticks([]);label(a,title)
        for y,key,name in zip(yy,order,names):
            c=blue if y<4 else orange if y<8 else teal
            m=float(summary[key][field]);s=float(summary[key][field+'_sd'])
            a.hlines(y,3,m,color=c,lw=2,alpha=.25)
            a.errorbar(m,y,xerr=s,fmt='o',ms=6,capsize=4,lw=1.6,color=c)
            a.text(1.05,y,fmt(m,2 if m<10 else 1),transform=a.get_yaxis_transform(),va='center',weight='bold',color=c)
            if not j:a.text(-.06,y,name,transform=a.get_yaxis_transform(),ha='right',va='center')
        if not j:
            for y,t,c in [(-1,'МАГНИТНАЯ КАРТА',blue),(4,'XY И КУРС НЕ ЗАДАНЫ',orange),(8,'XY И КУРС ЗАДАНЫ',teal)]:
                a.text(-.06,y,t,transform=a.get_yaxis_transform(),ha='right',va='center',fontsize=9,weight='bold',color=c)
    save(fig,'comparison','Логарифмическая шкала. Левее — точнее. В режиме exclusive один кандидат может обновить только одну ветвь за шаг.')
def distribution():
    fig=page(2,'Как часто ошибка укладывается в заданный радиус','Доля оценок с ошибкой до выбранного порога. Слева показаны первые 30 м, справа — крупные промахи.')
    keys=['NCC','STGRL_PF','cold_exclusive','warm_exclusive']
    colors=[gray,blue,orange,teal]
    legend(fig,list(zip(['NCC','STGRL + PF','ESKF · без исходных XY и курса','ESKF · с исходными XY и курсом'],colors)))
    for j in (0,1):
        a=fig.add_axes([.093+.473*j,.176,.389,.476])
        label(a,['Точность вблизи маршрута','Ошибки на всей шкале'][j])
        a.grid();a.set_ylim(0,102);a.set_yticks(range(0,101,20))
        a.set_xlabel('Радиус, м',labelpad=9)
        if not j:a.set_ylabel('Доля оценок, %',labelpad=10)
        if j:a.set_xscale('log');a.set_xlim(1,1000);a.set_xticks([1,10,100,1000],['1','10','100','1 000']);a.minorticks_off()
        else:a.set_xlim(0,30)
        a.axvline(10,ls='--',color=ink,lw=1)
        for k,c in zip(keys,colors):
            x=np.geomspace(1,1000,1500) if j else np.linspace(0,30,1500)
            q=np.mean([np.searchsorted(data[f'{k}_{s}'],x,side='right')/6718*100 for s in SEEDS],axis=0)
            a.plot(x,q,color=c,lw=2.5)
            if not j:a.plot(10,float(summary[k]['within10_pct']),'o',color=c,ms=7,mec='white')
    save(fig,'distribution','Оба банка работают в режиме exclusive. В радиус 10 м попали 31,2% оценок NCC, 46,6% STGRL + PF, 70,9% и 76,0% оценок банков.')
def trajectories():
    fig=page(3,'Как начальные координаты и курс влияют на траекторию','Проход RX  /  seed 71  /  три ESKF в режиме exclusive. Масштаб и начало координат для обоих вариантов одинаковы.')
    legend(fig,[('Опорная траектория',ink),('Начальные XY и курс не заданы',orange),('Начальные XY и курс заданы',teal)])
    gt=data['RX_ref'];t=data['RX_time']/60
    curves=[data['RX_'+m+'_exclusive'] for m in ['cold','warm']]
    allz=np.concatenate([gt]+curves)
    for j,(z,col) in enumerate(zip(curves,[orange,teal])):
        a=fig.add_axes([.065+j*.286,.16,.237,.505])
        label(a,['Начальные XY и курс не заданы','Начальные XY и курс заданы'][j]);a.grid()
        a.plot(gt.real,gt.imag,lw=3.6,c=ink);a.plot(z.real,z.imag,lw=1.3,c=col)
        a.scatter(0,0,s=55,c=ink,edgecolors='white',zorder=4)
        a.set_aspect('equal');a.set_xlim(allz.real.min()-21,allz.real.max()+21);a.set_ylim(allz.imag.min()-21,allz.imag.max()+21)
        a.set_xlabel('X, м');a.set_ylabel('Y, м');a.xaxis.set_major_locator(MaxNLocator(5))
        b=fig.add_axes([.666,.455-j*.288,.277,.203]);b.grid()
        e=abs(gt-z);b.plot(t,e,lw=1.15,c=col);b.fill_between(t,e,color=col,alpha=.10)
        b.set_xlim(0,t[-1]);b.set_ylim(bottom=0);label(b,'Ошибка, м   ·   средняя '+fmt(e.mean()))
        if j:b.set_xlabel('Время после первой оценки, мин')
    save(fig,'trajectories','RX — сложный проход. Точка отмечает начало опорной траектории. Линии соединяют соседние оценки, включая скачки привязки.')
def routes():
    fig=page(4,'Где возникают крупные промахи','Три ESKF в режиме exclusive  /  средние значения метрик по трём запускам. В каждой ячейке указана ошибка в метрах.')
    rows=[r for s in SEEDS for r in read(REF/f'{s}_bank_evo.csv')]
    for j,(key,title) in enumerate([('median_m','Медиана'),('mean_abs_m','Средняя ошибка'),('p95_m','95-й процентиль')]):
        a=fig.add_axes([.117+.286*j,.201,.251,.477]);label(a,title)
        arr=np.array([[np.mean([float(r[key]) for r in rows if r['run']==run and r['mode']==m+'_exclusive']) for m in ['cold','warm']] for run in RUNS])
        cmap=LinearSegmentedColormap.from_list('heat',['#E6F5F2','#A5DED5','#FFE3B2','#DE7842','#982F25'])
        a.imshow(np.log10(np.maximum(1,arr)),aspect='auto',vmin=0,vmax=2.5,cmap=cmap)
        a.set_xticks([0,1],['По карте','Заданы']);a.xaxis.tick_top()
        a.set_yticks(range(7),RUNS if j==0 else ['']*7)
        for (i,k),v in np.ndenumerate(arr):
            a.text(k,i,fmt(v),ha='center',va='center',size=12,weight='bold',color='white' if v>80 else ink)
        for i in range(6):a.axhline(i+.5,color='white',lw=2)
        a.axvline(.5,color='white',lw=2)
    fig.text(.117,.128,'Слева начальные координаты и курс определяются по карте, справа они заданы.',size=11,color=gray)
    save(fig,'routes','F9, FN, RN — кампус. C10 и CN — кольцевой маршрут. RX — комбинированный маршрут. L3 — библиотека.')
def atlas():
    fig=page(5,'Траектории на всех семи проходах','Три ESKF с заданными XY и курсом  /  режим exclusive  /  seed 71. Подпись у каждого маршрута показывает медиану ошибки.')
    legend(fig,[('Опорная траектория',ink),('Оценка положения',teal)])
    for j,run in enumerate(RUNS):
        x=.045+(j%4)*.231
        y=.423-(j//4)*.316
        a=fig.add_axes([x,y,.208,.246])
        g=data[run+'_ref'];z=data[run+'_warm_exclusive']
        a.plot(g.real,g.imag,c=ink,lw=3)
        a.plot(z.real,z.imag,c=teal,lw=1.15)
        a.scatter(0,0,s=30,c=ink,edgecolors='white',zorder=4)
        a.set_aspect('equal');a.grid()
        a.tick_params(labelsize=8)
        a.xaxis.set_major_locator(MaxNLocator(2 if run in ('C10','CN') else 4));a.yaxis.set_major_locator(MaxNLocator(4))
        fig.text(x+.104,y+.262,run+'   ·   '+fmt(np.median(abs(g-z)),2)+' м',weight='bold',ha='center')
    fig.text(.76,.284,'Как читать карты',weight='bold',size=13)
    fig.text(.76,.14,'X и Y указаны в метрах.\nНачало отсчёта — первая\nопорная точка. Масштаб\nподобран отдельно для\nкаждого прохода.',linespacing=1.45,color=gray)
    save(fig,'atlas','Линии соединяют соседние оценки раз в секунду. Для каждого прохода первые 20 секунд нужны для заполнения окна.')
with PdfPages(D/'mag4d_figures.pdf',metadata={'CreationDate':None,'ModDate':None}) as pdf:
    comparison();distribution();trajectories();routes();atlas()
