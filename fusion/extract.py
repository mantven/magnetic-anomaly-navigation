import sqlite3,struct,sys,time,re
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'repeatability'))
from common import names,TEST,TRAIN,DATA
def extract(k):
    folder=DATA/'bags'/names[k]
    path=next(folder.glob('*.db3'))
    db=sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)
    db.execute('pragma mmap_size=2147483648')
    topic=db.execute("select id from topics where name='/livox/imu'").fetchone()[0]
    start=time.time()
    seq=[]
    for d, in db.execute('select data from messages not indexed where topic_id=?',(topic,)):
        assert d[:2]==b'\x00\x01' and len(d)>=316
        s,ns=struct.unpack_from('<iI',d,4)
        seq.append((s+ns/1e9,*struct.unpack_from('<3d',d,len(d)-192),*struct.unpack_from('<3d',d,len(d)-96)))
        if len(seq)%50000==0:print(k,len(seq),round(time.time()-start),flush=True)
    db.close()
    a=np.asarray(seq)
    expected=int(re.search(r'name: /livox/imu.*?message_count: (\d+)',(folder/'metadata.yaml').read_text(),re.S)[1])
    assert len(a)==expected and np.isfinite(a).all()
    np.save(HERE/'imu'/(k+'.npy'),a[np.argsort(a[:,0])])
    print('done',k,len(a),np.median(np.diff(a[:,0])),flush=True)
if __name__=='__main__':
    (HERE/'imu').mkdir(exist_ok=True)
    for k in TRAIN+['F8']+TEST:
        if not (HERE/'imu'/(k+'.npy')).exists():extract(k)
