"""Training utilities; no raw-signal processing or window construction."""
import csv,hashlib,json,os,random
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True

def save_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); tmp.replace(path)

def atomic_torch(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp'); torch.save(obj,tmp); tmp.replace(path)

def array_hash(a): return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def signature(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def read_json(path): return json.loads(Path(path).read_text())
def rows(path,data):
    if not data: return
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in data for k in row))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(data)

def splits(data,y):
    data=Path(data); files=[data/'splits'/f'outer{k}.npz' for k in [1,2]]
    if any(p.exists() for p in files):
        if not all(p.exists() for p in files): raise ValueError('Provide both outer split files')
        result=[]
        for path in files:
            with np.load(path,allow_pickle=False) as z: result.append((z['train'].copy(),z['test'].copy()))
    else: result=list(StratifiedKFold(2,shuffle=True,random_state=1000).split(np.zeros(len(y)),y))
    seen=np.zeros(len(y),dtype='int8')
    for tr,te in result:
        if tr.dtype.kind not in 'iu' or te.dtype.kind not in 'iu' or tr.ndim!=1 or te.ndim!=1: raise ValueError('Split indices must be integer vectors')
        if len(np.unique(tr))!=len(tr) or len(np.unique(te))!=len(te) or np.intersect1d(tr,te).size or not np.array_equal(np.sort(np.r_[tr,te]),np.arange(len(y))): raise ValueError('Invalid two-fold partition')
        if len(np.unique(y[tr]))!=2: raise ValueError('Training fold requires both labels')
        seen[te]+=1
    if not (seen==1).all(): raise ValueError('Each window must be tested exactly once')
    return result

def labels(data):
    y=np.load(Path(data)/'y.npy',allow_pickle=False)
    if y.ndim!=1 or not np.isin(y,[0,1]).all() or len(np.unique(y))!=2: raise ValueError('y.npy must be binary [N] with both labels')
    return y

def metrics(y,p):
    from sklearn.metrics import roc_auc_score,average_precision_score
    return dict(n=len(y),n_positive=int(y.sum()),auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,average_precision=float(average_precision_score(y,p)) if y.sum() else None)

def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
def restore_rng(s):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'].cpu())
    if s['cuda'] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all([v.cpu() for v in s['cuda']])
