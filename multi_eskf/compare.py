from run_bank import *
from evaluate import read,metrics
from predict_multi import export
def main():
    summary=[];runs=[];changes=[];fail=[];opportunities=[]
    for mode,single in [('warm','track30'),('cold','cold30')]:
        groups={name:[] for name in ['single','raw','bank','exclusive','oracle']}
        for k in TEST:
            gt=load(k).xy[199::10]
            ref=read(k,single)
            a=np.load(OUTDIR/f'{k}_{mode}.npz')
            raw=np.load(OUTDIR/f'{k}_{mode}_raw.npz')
            alt=np.load(OUTDIR/f'{k}_{mode}_exclusive.npz')
            t=a['timestamp']
            np.testing.assert_allclose(t,ref['timestamp'],rtol=0,atol=.00001)
            states=a['state'];cov=a['cov'];s=a['selected'];events=a['event'];age=a['age']
            if mode=='warm':
                np.testing.assert_allclose(states[:,0,:2],np.c_[ref['x'],ref['y']],rtol=0,atol=.00001)
            np.testing.assert_allclose(cov,cov.swapaxes(-1,-2),rtol=0,atol=1.e-8)
            assert np.linalg.eigvalsh(cov).min()>-1.e-9 and np.isfinite(states).all()
            assert np.all(np.std(states[-1,:,10:16],axis=0)>0)
            export(OUTDIR/f'{k}_{mode}.csv',t,a)
            e=np.linalg.norm(states[:,:,:2]-gt[:,None],axis=-1)
            pre=np.linalg.norm(a['prior']-gt[:,None],axis=-1)
            i=np.arange(len(t))
            selected=e[i,s]
            assigned=np.where(alt['event']=='update',alt['association'],0)
            assert all(len(set(row[row>0]))==np.count_nonzero(row) for row in assigned)
            for key,err in zip(groups,[ref['error'],np.linalg.norm(raw['state'][i,raw['selected'],:2]-gt,axis=1),selected,np.linalg.norm(alt['state'][i,alt['selected'],:2]-gt,axis=1),e.min(1)]):
                groups[key].append(err)
                runs.append(dict(mode=mode,run=k,method=key,**metrics(err)))
            for j in np.flatnonzero(np.diff(s))+1:
                b=s[j-1];c=s[j]
                assert events[j,b]!='seed'
                changes.append(dict(mode=mode,run=k,second=j,old=b+1,new=c+1,old_error=e[j,b],new_error=e[j,c],age=age[j,c],jump=np.linalg.norm(states[j,b,:2]-states[j,c,:2])))
            # Identify harmful corrections on the published track.
            bad=(events[i,s]=='update')&(selected>10)&(selected-pre[i,s]>=2)
            for j in np.flatnonzero(bad):
                b=s[j]
                backups=[h for h in range(3) if h!=b and age[j,h]>=4 and e[j,h]<=10]
                used=-1
                for l in range(j+1,min(len(t),j+31)):
                    if s[l] in backups and age[l,s[l]]>=age[j,s[l]]+l-j and e[l,s[l]]<=10:
                        used=l-j;break
                fail.append(dict(mode=mode,run=k,second=j,branch=b+1,prior=pre[j,b],after=e[j,b],available=len(backups),recovered_s=used))
            opportunities.append(dict(mode=mode,run=k,missing=int((selected>10).sum()),available=int(((selected>10)&(e.min(1)<=10)).sum())))
        for key,values in groups.items():
            pooled=np.concatenate(values)
            assert len(pooled)==6718
            row=dict(mode=mode,method=key,**metrics(pooled))
            summary.append(row)
            print(mode,key,*(round(row[j],2) for j in ['mae','median','p95','hit10','bad100']))
    for name,data in [('summary',summary),('runs',runs),('switches',changes),('harmful',fail),('available',opportunities)]:
        if data:save(OUTDIR/(name+'.csv'),data)
    for m in ['warm','cold']:
        c=[r for r in changes if r['mode']==m]
        f=[r for r in fail if r['mode']==m]
        print(m,'switch',len(c),sum(r['old_error']>r['new_error'] for r in c),'bad',len(f),sum(r['available']>0 for r in f),sum(r['recovered_s']>0 for r in f))
if __name__=='__main__':main()
