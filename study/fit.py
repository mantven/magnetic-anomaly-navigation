from pathlib import Path
import sys,time,os
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'STGRL'))
SEEDS=(17,42,71)
def fit(seed):
    import train,torch
    train.SEED=seed
    train.OUT=D/'models'/str(seed)
    torch.set_num_threads(2)
    start=time.perf_counter()
    with train.threadpool_limits(1,user_api='blas'):
        train.fit('robust',16)
    (train.OUT/'elapsed.txt').write_text(str(time.perf_counter()-start))
    print('done',seed,flush=True)
if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS']='1'
    with ProcessPoolExecutor(max_workers=int(os.getenv("WORKERS","1"))) as pool:list(pool.map(fit,SEEDS))
